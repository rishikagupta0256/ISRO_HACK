import torch
from models.generator import GeneratorUNet

def load_colorization_model(weights_path, device):
    """
    Loads the trained Pix2Pix Generator once. Mirrors the loading logic
    from our evaluation scripts, but isolated here so the pipeline module
    doesn't need to duplicate this logic.
    """
    generator = GeneratorUNet().to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        generator.load_state_dict(checkpoint["model_state_dict"])
    else:
        generator.load_state_dict(checkpoint)
    generator.eval()
    return generator

def colorize_ir_patch(ir_patch, generator, device):
    """
    Runs one preprocessed IR patch (values 0-1, shape (H,W)) through the
    Generator and returns a colorized RGB patch (values 0-1, shape (H,W,3)).
    Identical logic to our test scripts — centralized here so it's not
    duplicated across every file that needs colorization.
    """
    ir_tensor = torch.from_numpy(ir_patch * 2 - 1).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        fake_rgb = generator(ir_tensor)
    fake_rgb = fake_rgb.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return (fake_rgb + 1) / 2