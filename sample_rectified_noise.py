import torch
import torch.distributed as dist
from models import SiT_models, build_rectified_noise
from download import CONFIGS, add_weight_args, find_model, resolve_weight
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from train_utils import parse_ode_args, parse_sde_args, parse_transport_args
from tqdm import tqdm
import os
from PIL import Image
from pic_npz import create_npz_from_sample_folder
import math
import argparse
import sys


def main(mode, args):
    """
    Run sampling.
    """
    torch.backends.cuda.matmul.allow_tf32 = args.tf32  # True: fast but may lead to some small numerical differences
    assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU."
    torch.set_grad_enabled(False)
    # Setup DDP:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    if args.dataset:
        if rank != 0:
            dist.barrier()
        if args.sitf2_ckpt is None:
            args.sitf2_ckpt = resolve_weight(args, head=True)
        if args.ckpt is None:
            args.ckpt = resolve_weight(args)
        if rank == 0:
            dist.barrier()
    if args.ckpt is None:
        assert args.model == "SiT-XL/2", "Only SiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        assert args.image_size == 256, "512x512 models are not yet available for auto-download." # remove this line when 512x512 models are available
        args.ckpt = "SiT-XL-2-256x256.pt"

    latent_size = args.image_size // 8
    state = find_model(args.sitf2_ckpt)
    state = state.get("model", state)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    combined_model = build_rectified_noise(
        args.model, latent_size, args.num_classes, args.depth, args.learn_mu,
        use_endpoint_tokens="pos_embed" in state, taper_noise=args.taper_noise,
    ).to(device).eval()
    sitf1 = combined_model.sitf1
    backbone = find_model(args.ckpt)
    sitf1.load_state_dict(backbone.get("model", backbone))
    combined_model.sitf2.load_state_dict(state)
    del backbone, state
    assert args.cfg_scale >= 1.0
    using_cfg = args.cfg_scale > 1.0

    transport = create_transport(
        args.path_type,
        args.prediction,
        args.train_eps,
        args.sample_eps
    )
    sampler = Sampler(transport)
    mean_only = mode == "ODE"
    if mode == "ODE":
        sample_fn = sampler.sample_ode(
            sampling_method=args.sampling_method,
            num_steps=args.num_sampling_steps,
            atol=args.atol,
            rtol=args.rtol,
        )
    elif mode == "SDE":
        sample_fn = sampler.sample_sde(
            sampling_method=args.sampling_method,
            diffusion_form=args.diffusion_form,
            diffusion_norm=args.diffusion_norm,
            brownian_scale=args.brownian_scale,
            variance_share=args.variance_share,
            independent_velocity_noise=True,
            last_step=args.last_step,
            last_step_size=args.last_step_size,
            num_steps=args.num_sampling_steps,
        )
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}", local_files_only=args.offline).to(device)

    # Create folder to save samples:
    backbone_name = os.path.splitext(os.path.basename(args.ckpt))[0]
    head_name = os.path.splitext(os.path.basename(args.sitf2_ckpt))[0]
    head_type = "mu" if args.learn_mu else "sigma"
    folder_name = (
        f"depth-{head_type}-{args.depth}-{head_name}-{backbone_name}-"
        f"cfg-{args.cfg_scale}-{args.per_proc_batch_size}-"
        f"{mode}-{args.num_sampling_steps}-{args.sampling_method}"
    )
    if mode == "SDE":
        folder_name += f"-{args.diffusion_form}-{args.last_step}-{args.last_step_size}-independent"
    if mean_only:
        folder_name += "-mean"
    elif args.taper_noise:
        folder_name += "-taper"
    if mode == "SDE" and args.variance_share is not None:
        folder_name += f"-share-{args.variance_share}"
    if args.sample_classes != args.num_classes:
        folder_name += f"-classes-{args.sample_classes}"
    if mode == "SDE" and args.diffusion_norm != 1:
        folder_name += f"-norm-{args.diffusion_norm}"
    if mode == "SDE" and args.brownian_scale != 1:
        folder_name += f"-brownian-{args.brownian_scale}"
    sample_folder_dir = f"{args.sample_dir}/{folder_name}-candidates-{args.num_candidates}"
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    # Figure out how many samples we need to generate on each GPU and how many iterations we need to run:
    n = args.per_proc_batch_size
    global_batch_size = n * dist.get_world_size()
    iterations = math.ceil(args.num_fid_samples / global_batch_size)
    pbar = range(iterations)
    pbar = tqdm(pbar) if rank == 0 else pbar
    total = 0
    
    for batch_index in pbar:
        torch.manual_seed(args.global_seed + batch_index * dist.get_world_size() + rank)
        y = torch.randint(0, args.sample_classes, (n,), device=device)

        cand = max(1, int(args.num_candidates))
        if cand > 1:
            z_cand = torch.randn(n * cand, sitf1.in_channels, latent_size, latent_size, device=device)
            y_cand = y.repeat_interleave(cand)
            t_eval = torch.zeros(n * cand, device=device)
            sitf2_out = combined_model(z_cand, t_eval, y_cand, mean_only=mean_only).to(torch.float32)
            score = sitf2_out.reshape(n, cand, -1).pow(2).mean(dim=2)  # [n, cand]
            best_idx = torch.argmax(score, dim=1)
            row_idx = torch.arange(n, device=device)
            z = z_cand.reshape(n, cand, *z_cand.shape[1:])[row_idx, best_idx].contiguous()
        else:
            z = torch.randn(n, sitf1.in_channels, latent_size, latent_size, device=device)
        # Setup classifier-free guidance:
        if using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.full_like(y, args.num_classes)
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        else:
            model_kwargs = dict(y=y)
        samples = sample_fn(z, combined_model, include_velocity=True, mean_only=mean_only, **model_kwargs)[-1]
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
        samples = vae.decode(samples / 0.18215).sample
        samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        # Save samples to disk as individual .png files
        for i, sample in enumerate(samples):
            index = i * dist.get_world_size() + rank + total
            if index >= args.num_fid_samples:
                break
            Image.fromarray(sample).save(f"{sample_folder_dir}/{index:06d}.png")
        total += global_batch_size

    # Make sure all processes have finished saving their samples before attempting to convert to .npz
    dist.barrier()
    if rank == 0:
        create_npz_from_sample_folder(sample_folder_dir, args.num_fid_samples)
        print("Done.")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    if len(sys.argv) < 2:
        print("Usage: program.py <mode> [options]")
        sys.exit(1)
    
    mode = sys.argv[1]
    
    assert mode[:2] != "--", "Usage: program.py <mode> [options]"
    assert mode in ["ODE", "SDE"], "Invalid mode. Please choose 'ODE' or 'SDE'"

    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae",  type=str, choices=["ema", "mse"], default="ema")
    parser.add_argument("--sample-dir", type=str, default="samples")
    parser.add_argument("--per-proc-batch-size", type=int, default=12)
    parser.add_argument("--num-fid-samples", type=int, default=50_000)
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--sample-classes", type=int, help="Sample labels from 0 to this count minus one")
    parser.add_argument("--cfg-scale",  type=float, default=1.0)
    parser.add_argument("--num-sampling-steps", type=int, default=100)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True,
                        help="By default, use TF32 matmuls. This massively accelerates sampling on Ampere GPUs.")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a SiT checkpoint.")
    parser.add_argument("--sitf2-ckpt", type=str, help="Path to SiTF2 checkpoint")
    parser.add_argument("--learn-mu", action=argparse.BooleanOptionalAction, default=True,
                        help="Whether to learn mu parameter")
    parser.add_argument("--depth", type=int, default=2,
                        help="Depth parameter for SiTF2 model")
    parser.add_argument("--taper-noise", action="store_true", help="Scale the learned noise standard deviation by 1 - t")
    parser.add_argument("--num-candidates", type=int, default=1, help="Number of candidate initial latents")
    parse_transport_args(parser)
    if mode == "ODE":
        parse_ode_args(parser)
        # Further processing for ODE
    elif mode == "SDE":
        parse_sde_args(parser)
        parser.add_argument("--variance-share", type=float, help="Fraction of total step variance assigned by the learned variance map")
        # Further processing for SDE

    add_weight_args(parser)
    selected, _ = parser.parse_known_args(sys.argv[2:])
    if selected.dataset:
        if selected.depth not in (0, 1, 2):
            parser.error("Dataset presets require depth 0, 1 or 2")
        preset = CONFIGS[selected.dataset]["sampling"]
        if mode == "ODE":
            preset = {k: v for k, v in preset.items() if hasattr(selected, k) and k not in ("sampling_method", "taper_noise")}
        parser.set_defaults(depth=1, **preset)
    args = parser.parse_args(sys.argv[2:])
    if not args.dataset and not args.sitf2_ckpt:
        parser.error("Provide --dataset or --sitf2-ckpt")
    if args.sample_classes is None:
        args.sample_classes = args.num_classes
    if not 1 <= args.sample_classes <= args.num_classes:
        parser.error("--sample-classes must be between 1 and --num-classes")
    if args.num_fid_samples < 1 or args.per_proc_batch_size < 1 or args.num_sampling_steps < 2:
        parser.error("Sampling requires positive sample and batch sizes and at least two steps")
    if mode == "SDE" and args.variance_share is not None and not args.taper_noise:
        parser.error("--variance-share requires --taper-noise")
    main(mode, args)
