from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from pathlib import Path
from PIL import Image
import numpy as np
import os

load_dotenv()

### VARIABLES ###
base_model = init_chat_model(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    model='deepseek-flash',
    base_url='https://api.deepseek.com'
)

model_without_thought = init_chat_model(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    model='deepseek-flash',
    base_url='https://api.deepseek.com',
    extra_body={'thinking': {'type': 'disabled'}}
)

SITE_DIR = Path(__file__).parent / 'workspace'
SITE_DIR.mkdir(parents=True, exist_ok=True)

### TOOLS / FUNCTIONS ###
@tool
def read_file(path: str) -> str:
    '''
        Reads files from the site directory

        args:
            path: path to file relative to the site directory
    '''

    return (SITE_DIR / path).read_text()

@tool
def write_file(path: str, content: str):
    '''
        Writes files to the site directory

        args:
            path: path to file relative to the site directory
            content: content to write to the file
    '''

    (SITE_DIR / path).write_text(data=content, encoding='utf-8')

@tool
def generate_image(filename: str, pixel_array: list):
    '''
        Generates a grid of pixels
        args:
            filename: filename of image including extension
            pixel_array: an array of pixel values each having [red, green, blue].
    '''

    rgb_array = np.array(
        pixel_array,
        dtype=np.uint8
    )

    Image.fromarray(rgb_array, mode='RGB').save(filename)

tools = [
    read_file,
    write_file,
    generate_image,
]

tools_by_name = {tool.name: tool for tool in tools}

model_with_tools = base_model.bind_tools([read_file, write_file])
artist_model = base_model.bind_tools([generate_image])