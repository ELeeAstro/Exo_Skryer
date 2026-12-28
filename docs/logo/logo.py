"""Make the logo."""

import os
from PIL import Image

logo_dir = os.path.dirname(__file__)
png_path = os.path.join(logo_dir, 'logo.png')
ico_path = os.path.join(logo_dir, 'logo.ico')

# Icon file
img = Image.open(png_path)
img.save(ico_path)
