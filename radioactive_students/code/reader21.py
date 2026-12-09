"""Frozen SD2.1 Structure32 semantic reader, self-contained copy of the harness SemanticExtractor (semantic_carrier.py).

    RGB [-1, 1] -> SD2.1 VAE posterior mean * scaling_factor -> clean SD2.1 UNet at timestep 0, prompt-conditioned with
    the SD2.1 text encoder (max_length padding) -> mid-block output -> global average pooling -> 1280-d feature.
Everything FP32; up-blocks are never run (the forward stops at the mid-block hook).
"""
import torch


class _MidBlockReady(Exception):
    pass


class Reader21:
    def __init__(self, model_dir, device='cuda'):
        from diffusers import StableDiffusionPipeline
        pipe = StableDiffusionPipeline.from_pretrained(str(model_dir), torch_dtype=torch.float32, safety_checker=None,
                                                       requires_safety_checker=False, local_files_only=True)
        self.vae, self.unet, self.tokenizer, self.text_encoder = pipe.vae, pipe.unet, pipe.tokenizer, pipe.text_encoder
        self.device = device
        for m in (self.vae, self.unet, self.text_encoder):
            m.eval().requires_grad_(False).to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def text(self, prompts):
        tokens = self.tokenizer(prompts, padding='max_length', truncation=True,
                                max_length=self.tokenizer.model_max_length, return_tensors='pt')
        return self.text_encoder(tokens.input_ids.to(self.device))[0]

    @torch.no_grad()
    def encode_image(self, images, prompts):
        z = self.vae.encode(images.to(self.device, torch.float32)).latent_dist.mean * self.vae.config.scaling_factor
        hidden, captured = self.text(prompts), []

        def capture(module, args, output):
            captured.append(output)
            raise _MidBlockReady()
        handle = self.unet.mid_block.register_forward_hook(capture)
        try:
            try:
                self.unet(z.float(), torch.zeros(len(z), device=self.device, dtype=torch.long), encoder_hidden_states=hidden.float())
            except _MidBlockReady:
                pass
        finally:
            handle.remove()
        if len(captured) != 1 or captured[0].ndim != 4:
            raise RuntimeError('Expected exactly one BCHW mid-block output')
        f = captured[0].float().mean((-2, -1))
        if not torch.isfinite(f).all():
            raise RuntimeError('nonfinite features')
        return f
