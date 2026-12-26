"""
Checkpoint loader for TriGLFormer-V state branches.

Loads the v2cls VMamba-Tiny classification checkpoint
(vssm1_tiny_0230s_ckpt_epoch_264.pth) into the three pretrained VSSBlocks
inside a TriGLFormerVMamba model, using a reversed-stage mapping that
aligns semantic levels:

    decoder.b4.state_branch.vss_block  <-  layers.3.blocks.0   (dim 768)
    decoder.b3.state_branch.vss_block  <-  layers.2.blocks.0   (dim 384)
    decoder.b2.state_branch.vss_block  <-  layers.1.blocks.0   (dim 192)

Only the vss_block submodule receives pretrained weights; proj_in and
proj_out train from scratch (with proj_out zero-initialised).

Loads with strict=True per block so any structural mismatch fails loudly
at first run instead of silently corrupting weights.
"""
import torch


DEFAULT_MAPPING = {
    "decoder.b4.state_branch.vss_block": "layers.3.blocks.0",
    "decoder.b3.state_branch.vss_block": "layers.2.blocks.0",
    "decoder.b2.state_branch.vss_block": "layers.1.blocks.0",
}


def _get_submodule(root, dotted_name):
    module = root
    for attr in dotted_name.split("."):
        module = getattr(module, attr)
    return module


def load_vmamba_pretrained(model, ckpt_path, mapping=None, strict=True, verbose=True):
    """
    Args:
        model:      TriGLFormerVMamba instance (or anything exposing the
                    submodule paths in `mapping`).
        ckpt_path:  path to the VMamba .pth file. State-dict may be either
                    {'model': <sd>} or a bare state-dict.
        mapping:    optional override; dict[dst_dotted_path -> ckpt_prefix].
        strict:     forwarded to load_state_dict. Default True.
        verbose:    print per-block load report.

    Returns:
        dict with keys {'loaded', 'missing', 'unexpected'} totalling across
        all blocks.
    """
    if mapping is None:
        mapping = DEFAULT_MAPPING

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt

    totals = {"loaded": 0, "missing": 0, "unexpected": 0}

    if verbose:
        print(f"[vmamba_loader] checkpoint: {ckpt_path}")
        print(f"[vmamba_loader] total ckpt keys: {len(state)}")

    for dst_path, src_prefix in mapping.items():
        src_prefix_dot = src_prefix + "."
        block_state = {
            k[len(src_prefix_dot):]: v
            for k, v in state.items()
            if k.startswith(src_prefix_dot)
        }
        if not block_state:
            raise RuntimeError(
                f"[vmamba_loader] no keys found in checkpoint with prefix '{src_prefix_dot}'"
            )

        target = _get_submodule(model, dst_path)
        result = target.load_state_dict(block_state, strict=strict)

        loaded = len(block_state) - len(result.unexpected_keys)
        totals["loaded"] += loaded
        totals["missing"] += len(result.missing_keys)
        totals["unexpected"] += len(result.unexpected_keys)

        if verbose:
            print(f"[vmamba_loader] {dst_path}  <-  {src_prefix}")
            print(f"                  block keys: {len(block_state)}  loaded: {loaded}")
            if result.missing_keys:
                print(f"                  missing    ({len(result.missing_keys)}): {result.missing_keys}")
            if result.unexpected_keys:
                print(f"                  unexpected ({len(result.unexpected_keys)}): {result.unexpected_keys}")

    if verbose:
        print(f"[vmamba_loader] TOTAL  loaded={totals['loaded']}  "
              f"missing={totals['missing']}  unexpected={totals['unexpected']}")

    return totals
