import torch
from diffusers import FluxPipeline, FluxKontextPipeline
from diffusers.utils import load_image
from huggingface_hub import login
import utils


login(utils.get_api_key('huggingface'))
# pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16, transformers=None)
# pipe = pipe.to("cuda")
# prompt = "A cat holding a sign that says hello world"
# image = pipe(
#     prompt,
#     height=1024,
#     width=1024,
#     guidance_scale=3.5,
#     num_inference_steps=50,
#     max_sequence_length=512,
# ).images[0]
# image.save("output.png")

pipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16)
pipe.to("cuda")

input_image = load_image("./output.png")

image = pipe(
  image=input_image,
  prompt="Add a hat to the cat",
  guidance_scale=2.5
).images[0]
image.save("output_kontext.png")