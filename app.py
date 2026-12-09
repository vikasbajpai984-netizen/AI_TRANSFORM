# IMPORTANT: Import spaces before importing torch
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import spaces
import torch
import gradio as gr
import gc

from PIL import Image
from torchvision import transforms

# Existing AdaIN implementation
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.set_num_threads(1)
torch.set_grad_enabled(False)

DEVICE = "cuda"

print("Loading AdaIN models...")


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

encoder = VGGEncoder("vgg_normalised.pth").to(DEVICE)

decoder = Decoder().to(DEVICE)

checkpoint = torch.load(
    "decoder_124.pth",
    map_location="cpu",
    weights_only=True
)

decoder.load_state_dict(checkpoint)

del checkpoint
gc.collect()

encoder.eval()
decoder.eval()

print("Models loaded successfully!")


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

content_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.ToTensor()
])

style_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])


# ==========================================
# 4. STYLE TRANSFER FUNCTION
# ==========================================

@spaces.GPU(duration=60)
def style_transfer(content_image, style_image, alpha):

    if content_image is None or style_image is None:
        raise gr.Error("Please upload both images.")

    content_image = content_image.convert("RGB")
    style_image = style_image.convert("RGB")

    content_tensor = content_transform(
        content_image
    ).unsqueeze(0).to(DEVICE)

    style_tensor = style_transform(
        style_image
    ).unsqueeze(0).to(DEVICE)

    alpha = float(alpha)

    with torch.inference_mode():

        # Extract features
        content_feats = encoder(
            content_tensor,
            is_test=True
        )

        style_feats = encoder(
            style_tensor,
            is_test=True
        )

        # Adaptive Instance Normalization
        stylized_feats = adaptive_instance_normalization(
            content_feats,
            style_feats
        )

        # Alpha blending
        stylized_feats = (
            alpha * stylized_feats
            + (1 - alpha) * content_feats
        )

        # Decode stylized features
        output = decoder(stylized_feats)

    # Convert tensor into PIL image
    output = output.squeeze(0).clamp(0, 1).cpu()

    result = transforms.ToPILImage()(output)

    # Release temporary memory
    del content_tensor
    del style_tensor
    del content_feats
    del style_feats
    del stylized_feats
    del output

    gc.collect()

    return result


# ==========================================
# 5. GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="AdaIN Neural Style Transfer",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # 🎨 AdaIN Neural Style Transfer

        ### Transform your images using Arbitrary Style Transfer.

        Upload a content image and a style image
        to generate your artistic masterpiece.
        """
    )

    with gr.Row():

        content_input = gr.Image(
            label="Content Image",
            type="pil"
        )

        style_input = gr.Image(
            label="Style Image",
            type="pil"
        )

    alpha_input = gr.Slider(
        minimum=0.0,
        maximum=1.0,
        value=1.0,
        step=0.05,
        label="Style Strength (Alpha)"
    )

    transfer_button = gr.Button(
        "✨ Transfer Style",
        variant="primary"
    )

    output_image = gr.Image(
        label="Generated Stylized Image",
        type="pil"
    )

    transfer_button.click(
        fn=style_transfer,
        inputs=[
            content_input,
            style_input,
            alpha_input
        ],
        outputs=output_image
    )

    gr.Markdown(
        """
        **How it works:**

        - Content Image: Provides the original structure.
        - Style Image: Provides artistic patterns and textures.
        - Alpha: Controls the strength of style transfer.

        Powered by PyTorch, VGG and AdaIN.
        """
    )


# ==========================================
# 6. LAUNCH APPLICATION
# ==========================================

demo.queue(default_concurrency_limit=1).launch()