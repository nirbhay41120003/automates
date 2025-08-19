import os
import pandas as pd
import requests
from PIL import Image, ImageDraw
from io import BytesIO

# === REQUIRED: Insert your API key below ===
MAPBOX_API_KEY = "pk.eyJ1Ijoic2h3dCIsImEiOiJjbG02MDNma3gweW83M2VueDFiNWdjMHIyIn0.RYodVaa_6b9apjAXAr6dLA"

# === Mapbox settings ===
MAPBOX_STYLE = "mapbox/streets-v12"  # or try 'satellite-v9'
MAPBOX_WIDTH = 512
MAPBOX_HEIGHT = 512
MAPBOX_ZOOM = 18  # Adjust for more/less road ahead

def generate_bev_image_map(csv_file, save_path, zoom=MAPBOX_ZOOM, size=256):
    df = pd.read_csv(csv_file)
    if len(df) < 7:
        print(f"⚠️ Skipping {csv_file} - not enough rows.")
        return

    # Use 7th row (index 6)
    row = df.iloc[6]
    lat, lon, bearing = row['latitude'], row['longitude'], row['bearing']

    # Mapbox rotates map using bearing; arrow stays upright
    url = (
        f"https://api.mapbox.com/styles/v1/{MAPBOX_STYLE}/static/"
        f"{lon},{lat},{zoom},{bearing}/{MAPBOX_WIDTH}x{MAPBOX_HEIGHT}"
        f"?access_token={MAPBOX_API_KEY}"
    )

    try:
        response = requests.get(url)
        response.raise_for_status()
    except Exception as e:
        print(f"❌ Failed to fetch map for {csv_file}: {e}")
        return

    # Load and process image
    img = Image.open(BytesIO(response.content)).convert("RGB")

    # Resize to standard output size (if needed)
    img = img.resize((size, size))

    # Draw arrow at 80% height (show more road ahead)
    draw = ImageDraw.Draw(img)
    arrow_x = size // 2
    arrow_y = int(size * 0.80)
    arrow_len = 20
    end_y = arrow_y - arrow_len

    draw.line([(arrow_x, arrow_y), (arrow_x, end_y)], fill='blue', width=4)
    draw.polygon([
        (arrow_x, end_y),
        (arrow_x - 5, end_y + 10),
        (arrow_x + 5, end_y + 10)
    ], fill='blue')

    img.save(save_path)
    print(f"✅ Saved BEV map: {save_path}")

def generate_all_maps(csv_files, save_dir="saved_image_maps"):
    os.makedirs(save_dir, exist_ok=True)
    for csv_file in csv_files:
        base = os.path.basename(csv_file).replace(".csv", ".png")
        save_path = os.path.join(save_dir, base)
        if not os.path.exists(save_path):
            generate_bev_image_map(csv_file, save_path)
        else:
            print(f"✔️ Already exists: {save_path}")