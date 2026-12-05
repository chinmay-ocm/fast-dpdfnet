"""
Universal pattern-driven T=1 ONNX graph optimizer for Ceva-IP/DPDFNet models.

Produces drop-in .onnx replacements (preserving sherpa-onnx metadata) by:
  1. Composing split linear convolutions (e.g. df_conv0 4x FLOP reduction) and restoring static shapes
  2. Fusing Split -> G x Gemm -> Concat GroupedLinear subgraphs into single grouped 1x1 Convs / BMMs
  3. Fusing 14-node unrolled PyTorch GRUCell subgraphs into native ONNX GRU(linear_before_reset=1)
  4. Optionally applying selective per-channel symmetric QInt8 quantization to recurrent matrices
     while keeping acoustic filterbanks (erb_fb, erb_inv_fb) and complex deep filtering in FP32.
"""

from __future__ import annotations

import copy
from pathlib import Path
import numpy as np


def _prune_dead_nodes_and_initializers(model):
    import onnx

    m = copy.deepcopy(model)
    changed = True
    while changed:
        changed = False
        used = {o.name for o in m.graph.output}
        for n in m.graph.node:
            for inp in n.input:
                if inp:
                    used.add(inp)
        kept = []
        for n in m.graph.node:
            if all(o not in used for o in n.output):
                changed = True
            else:
                kept.append(n)
        del m.graph.node[:]
        m.graph.node.extend(kept)

    used_inits = {inp for n in m.graph.node for inp in n.input if inp}
    kept_inits = [i for i in m.graph.initializer if i.name in used_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    del m.graph.value_info[:]
    return m


def _fuse_split_convs(model):
    import onnx
    from onnx import helper, numpy_helper

    m = copy.deepcopy(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits = list(m.graph.initializer)
    new_nodes = []

    has_df_conv0 = (
        "model.enc.df_conv0.1.convs.0.weight" in inits
        and "model.enc.df_conv0.1.convs.1.weight" in inits
    )
    df_conv0_pw_node = next((n for n in m.graph.node if n.name == "/model/enc/df_conv0/df_conv0.2/Conv"), None)

    if has_df_conv0 and df_conv0_pw_node is not None:
        w0 = inits["model.enc.df_conv0.1.convs.0.weight"]
        w1 = inits["model.enc.df_conv0.1.convs.1.weight"]
        w_pw = inits[df_conv0_pw_node.input[1]]
        b_pw_name = df_conv0_pw_node.input[2]

        c_half = w0.shape[0]
        w_block = np.zeros((2 * c_half, 2, w0.shape[2], w0.shape[3]), dtype=np.float32)
        w_block[:c_half, 0] = w0[:, 0]
        w_block[c_half:, 1] = w1[:, 0]
        w_fused = np.einsum("oc,cihw->oihw", w_pw[:, :, 0, 0], w_block).astype(np.float32)
        new_inits.append(numpy_helper.from_array(w_fused, "fast_dpdfnet.df_conv0.weight"))
    else:
        has_df_conv0 = False

    has_df_convp = (
        "model.df_dec.df_convp.1.convs.0.weight" in inits
        and "model.df_dec.df_convp.1.convs.1.weight" in inits
    )
    if has_df_convp:
        wp0 = inits["model.df_dec.df_convp.1.convs.0.weight"]
        wp1 = inits["model.df_dec.df_convp.1.convs.1.weight"]
        wp_fused = np.concatenate([wp0, wp1], axis=0).astype(np.float32)
        new_inits.append(numpy_helper.from_array(wp_fused, "fast_dpdfnet.df_convp.1.weight"))

    for n in m.graph.node:
        if has_df_conv0 and n.name.startswith("/model/enc/df_conv0/df_conv0.1/"):
            continue
        if has_df_conv0 and n.name == "/model/enc/df_conv0/df_conv0.2/Conv":
            new_nodes.append(
                helper.make_node(
                    "Conv",
                    inputs=["/model/enc/df_conv0_buffer/Transpose_1_output_0", "fast_dpdfnet.df_conv0.weight", b_pw_name],
                    outputs=list(n.output),
                    name="/model/enc/df_conv0/FusedConv0",
                    dilations=[1, 1],
                    group=1,
                    kernel_shape=[3, 3],
                    pads=[0, 1, 0, 1],
                    strides=[1, 1],
                )
            )
            continue
        if has_df_convp and n.name.startswith("/model/df_dec/df_convp/df_convp.1/"):
            if n.name == "/model/df_dec/df_convp/df_convp.1/Concat":
                new_nodes.append(
                    helper.make_node(
                        "Conv",
                        inputs=["/model/df_dec/df_convp_buffer/Transpose_1_output_0", "fast_dpdfnet.df_convp.1.weight"],
                        outputs=list(n.output),
                        name="/model/df_dec/df_convp/df_convp.1/GroupedConv",
                        dilations=[1, 1],
                        group=2,
                        kernel_shape=list(wp0.shape[2:]),
                        pads=[0, 0, 0, 0],
                        strides=[1, 1],
                    )
                )
            continue
        new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    return m


def _fuse_grouped_linears(model):
    import onnx
    from onnx import helper, numpy_helper

    m = copy.deepcopy(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits = list(m.graph.initializer)
    nodes = list(m.graph.node)

    out_producer = {o: idx for idx, n in enumerate(nodes) for o in n.output}
    in_consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n.input:
            in_consumers.setdefault(inp, []).append(idx)

    remove_indices: set[int] = set()
    replacements: dict[int, list] = {}

    for idx, n in enumerate(nodes):
        if n.op_type != "Split" or len(n.output) < 4:
            continue
        gemm_nodes = []
        valid = True
        for so in n.output:
            cons = in_consumers.get(so, [])
            if len(cons) != 1 or nodes[cons[0]].op_type != "Gemm":
                valid = False
                break
            gn = nodes[cons[0]]
            if gn.input[1] not in inits:
                valid = False
                break
            gemm_nodes.append(gn)
        if not valid:
            continue

        concat_idxs = set()
        for gn in gemm_nodes:
            cons = in_consumers.get(gn.output[0], [])
            if len(cons) != 1 or nodes[cons[0]].op_type != "Concat":
                valid = False
                break
            concat_idxs.add(cons[0])
        if not valid or len(concat_idxs) != 1:
            continue

        c_idx = next(iter(concat_idxs))
        concat_node = nodes[c_idx]
        if list(concat_node.input) != [gn.output[0] for gn in gemm_nodes]:
            continue

        G = len(gemm_nodes)
        ws = [inits[gn.input[1]] for gn in gemm_nodes]
        bs = [inits[gn.input[2]] if len(gn.input) > 2 and gn.input[2] in inits else np.zeros((ws[0].shape[0],), np.float32) for gn in gemm_nodes]
        c_out, c_in = ws[0].shape
        if any(w.shape != (c_out, c_in) for w in ws):
            continue

        x_in = n.input[0]
        y_out = concat_node.output[0]
        tag = "fast_gl." + n.name.strip("/").replace("/", ".")

        remove_indices.add(idx)
        for gn in gemm_nodes:
            remove_indices.add(out_producer[gn.output[0]])
        remove_indices.add(c_idx)

        # Use 1x1 grouped Conv when dimensions are static 2D [1, G*Cin], or 3D BMM when higher-rank (e.g. DPRNN blocks)
        w_mm = np.stack([w.T for w in ws], axis=0).astype(np.float32)  # [G, Cin, Cout]
        b_mm = np.concatenate(bs, axis=0).astype(np.float32)           # [G*Cout]
        sh_in = np.array([-1, G, c_in], dtype=np.int64)
        sh_out = np.array([-1, G * c_out], dtype=np.int64)

        new_inits.extend([
            numpy_helper.from_array(w_mm, f"{tag}.w"),
            numpy_helper.from_array(b_mm, f"{tag}.b"),
            numpy_helper.from_array(sh_in, f"{tag}.sh_in"),
            numpy_helper.from_array(sh_out, f"{tag}.sh_out"),
        ])
        replacements[c_idx] = [
            helper.make_node("Reshape", [x_in, f"{tag}.sh_in"], [f"{tag}.x3"], name=f"{n.name}_ReshIn"),
            helper.make_node("Transpose", [f"{tag}.x3"], [f"{tag}.xg"], name=f"{n.name}_TrIn", perm=[1, 0, 2]),
            helper.make_node("MatMul", [f"{tag}.xg", f"{tag}.w"], [f"{tag}.yg"], name=f"{n.name}_BMM"),
            helper.make_node("Transpose", [f"{tag}.yg"], [f"{tag}.y3"], name=f"{n.name}_TrOut", perm=[1, 0, 2]),
            helper.make_node("Reshape", [f"{tag}.y3", f"{tag}.sh_out"], [f"{tag}.y2"], name=f"{n.name}_ReshOut"),
            helper.make_node("Add", [f"{tag}.y2", f"{tag}.b"], [y_out], name=f"{n.name}_Bias"),
        ]

    new_nodes = []
    for idx, n in enumerate(nodes):
        if idx in replacements:
            new_nodes.extend(replacements[idx])
        elif idx not in remove_indices:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    return m


def _fuse_grucells_to_native_gru(model):
    import onnx
    from onnx import helper, numpy_helper

    m = copy.deepcopy(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits = list(m.graph.initializer)
    nodes = list(m.graph.node)
    by_name = {n.name: n for n in nodes}

    gru_prefixes = sorted({n.name.rsplit("/grucell/", 1)[0] for n in nodes if "/grucell/" in n.name})
    if not gru_prefixes:
        return m

    def rzn_to_zrh(arr: np.ndarray) -> np.ndarray:
        r, z, n_gate = np.split(arr, 3, axis=0)
        return np.concatenate([z, r, n_gate], axis=0)

    remove_names: set[str] = set()
    insert_at: dict[str, list] = {}

    for pref in gru_prefixes:
        gx_name = f"{pref}/grucell/Gemm"
        gh_name = f"{pref}/grucell/Gemm_1"
        add3_name = f"{pref}/grucell/Add_3"
        rin_name = f"{pref}/Reshape"
        rout_name = f"{pref}/Reshape_1"
        if not all(k in by_name for k in (gx_name, gh_name, add3_name, rin_name, rout_name)):
            continue

        gemm_x = by_name[gx_name]
        gemm_h = by_name[gh_name]
        add_3 = by_name[add3_name]
        resh_in = by_name[rin_name]
        resh_out = by_name[rout_name]

        w_ih_raw = inits[gemm_x.input[1]]
        hidden = w_ih_raw.shape[0] // 3
        in_dim = w_ih_raw.shape[1]

        w_ih = rzn_to_zrh(w_ih_raw)[None, :, :].astype(np.float32)
        w_hh = rzn_to_zrh(inits[gemm_h.input[1]])[None, :, :].astype(np.float32)
        b_ih = rzn_to_zrh(inits[gemm_x.input[2]])
        b_hh = rzn_to_zrh(inits[gemm_h.input[2]])
        b_all = np.concatenate([b_ih, b_hh], axis=0)[None, :].astype(np.float32)

        tag = "fast_gru." + pref.strip("/").replace("/", ".")
        new_inits.extend([
            numpy_helper.from_array(w_ih, f"{tag}.W"),
            numpy_helper.from_array(w_hh, f"{tag}.R"),
            numpy_helper.from_array(b_all, f"{tag}.B"),
            numpy_helper.from_array(np.array([1, -1, in_dim], dtype=np.int64), f"{tag}.sh_x"),
            numpy_helper.from_array(np.array([1, -1, hidden], dtype=np.int64), f"{tag}.sh_h"),
            numpy_helper.from_array(np.array([-1, hidden], dtype=np.int64), f"{tag}.sh_y"),
            numpy_helper.from_array(np.array([-1], dtype=np.int64), f"{tag}.sh_1d"),
        ])

        for n in nodes:
            if n.name.startswith(f"{pref}/grucell/") or n.name in (rin_name, rout_name):
                remove_names.add(n.name)

        insert_at[rout_name] = [
            helper.make_node("Reshape", [gemm_x.input[0], f"{tag}.sh_x"], [f"{tag}.x3"], name=f"{pref}/ReshX"),
            helper.make_node("Reshape", [resh_in.input[0], f"{tag}.sh_h"], [f"{tag}.h3"], name=f"{pref}/ReshH"),
            helper.make_node(
                "GRU",
                inputs=[f"{tag}.x3", f"{tag}.W", f"{tag}.R", f"{tag}.B", "", f"{tag}.h3"],
                outputs=[f"{tag}.y4", f"{tag}.hy3"],
                name=f"{pref}/NativeGRU",
                hidden_size=hidden,
                linear_before_reset=1,
            ),
            helper.make_node("Reshape", [f"{tag}.hy3", f"{tag}.sh_y"], [add_3.output[0]], name=f"{pref}/ReshY"),
            helper.make_node("Reshape", [f"{tag}.hy3", f"{tag}.sh_1d"], [resh_out.output[0]], name=f"{pref}/ReshState"),
        ]

    new_nodes = []
    for n in nodes:
        if n.name in insert_at:
            new_nodes.extend(insert_at[n.name])
        elif n.name not in remove_names:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    return m


def _gemms_to_matmul_add(model):
    """Convert remaining Gemm(transB=1) nodes into MatMul + Add so ORT supports per-channel QInt8."""
    import onnx
    from onnx import helper, numpy_helper

    m = copy.deepcopy(model)
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_inits = list(m.graph.initializer)
    new_nodes = []
    mm_names: list[str] = []
    added_w: set[str] = set()

    for n in m.graph.node:
        if n.op_type == "Gemm" and len(n.input) >= 2 and n.input[1] in inits:
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            w = inits[n.input[1]]
            if attrs.get("transB", 0) == 1:
                w = w.T.copy()
            wt_name = n.input[1] + ".mm_T"
            if wt_name not in added_w:
                new_inits.append(numpy_helper.from_array(w.astype(np.float32), wt_name))
                added_w.add(wt_name)
            has_bias = len(n.input) > 2 and bool(n.input[2])
            mm_out = n.output[0] + "_mm_raw" if has_bias else n.output[0]
            mm_node_name = n.name + "_MatMul"
            mm_names.append(mm_node_name)
            new_nodes.append(helper.make_node("MatMul", [n.input[0], wt_name], [mm_out], name=mm_node_name))
            if has_bias:
                new_nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=n.name + "_Bias"))
        else:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    return _prune_dead_nodes_and_initializers(m), mm_names


def optimize_t1_onnx(
    src_onnx: str | Path,
    dst_onnx: str | Path,
    quantize_qint8: bool = False,
) -> Path:
    """
    Optimize any upstream Ceva-IP/DPDFNet T=1 ONNX checkpoint into a faster drop-in ONNX file
    that remains 100% compatible with sherpa-onnx OnlineSpeechDenoiser / OfflineSpeechDenoiser.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path = Path(src_onnx)
    dst_path = Path(dst_onnx)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    orig = onnx.load(str(src_path))
    m = _fuse_split_convs(orig)
    m = _fuse_grouped_linears(m)

    if not quantize_qint8:
        m = _fuse_grucells_to_native_gru(m)
        m = _prune_dead_nodes_and_initializers(m)
        del m.metadata_props[:]
        m.metadata_props.extend(orig.metadata_props)
        onnx.save(m, str(dst_path))
        return dst_path

    # For QInt8, keep recurrent Gemms decomposed as MatMul+Add so ORT applies per-channel QInt8
    # strictly to recurrent matrices while preserving erb_fb / erb_inv_fb / df_op in FP32.
    m_mm, mm_names = _gemms_to_matmul_add(m)
    tmp_fp32 = dst_path.with_suffix(".tmp_fp32.onnx")
    try:
        onnx.save(m_mm, str(tmp_fp32))
        quantize_dynamic(
            str(tmp_fp32),
            str(dst_path),
            op_types_to_quantize=["MatMul"],
            nodes_to_quantize=mm_names,
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
        qm = onnx.load(str(dst_path))
        del qm.metadata_props[:]
        qm.metadata_props.extend(orig.metadata_props)
        onnx.save(qm, str(dst_path))
    finally:
        tmp_fp32.unlink(missing_ok=True)

    return dst_path
