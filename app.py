import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32,
    safety_checker=None
).to("cuda")

image = pipe(
    "tiburon en la playa con zapatillas nike, ultra detallado, 8k, fotorrealista",
    height=768,
    width=768,
    num_inference_steps=50,
    guidance_scale=9.0,
    num_images_per_prompt=1
).images

# Guarda todas las imágenes generadas
for i, img in enumerate(image):
    img.save(f"resultado_{i+1}.png")
    print(f"Imagen {i+1} guardada como 'resultado_{i+1}.png'")