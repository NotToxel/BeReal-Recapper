import os
import sys
import numpy as np
import librosa
import math
from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageStat
from moviepy.editor import *
import platform

# ================= CONFIGURATION & DEFAULTS =================
DEFAULT_CONFIG = {
    "input_folder": os.path.join(os.getcwd(), "__combined"),
    "output_file": "BeReel_Recap_Pro.mp4",
    "resolution": (1440, 1920),
    "fps": 30,
    # Timing
    "start_padding": 0.0,
    "end_padding": 0.0,
    "speed_mode": "constant",  # 'constant' or 'ramp' (slow-fast-slow)
    # Text
    "show_date": False,
    "font_name": "arial",  # Can be a name ("arial") or path
    "font_size": 80,
    "text_style": "smart",  # 'smart', 'box', 'simple'
    "text_position": "bottom",  # 'bottom', 'top', 'middle', 'bottom_left'
}


# ================= SYSTEM UTILS =================

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def get_font(font_name, size):
    """
    Robust font loader. Tries to load font by name, then by common system paths.
    """
    # 1. Try loading directly (works if in system path or full path provided)
    try:
        return ImageFont.truetype(f"{font_name}.ttf", size)
    except IOError:
        pass

    try:
        return ImageFont.truetype(font_name, size)
    except IOError:
        pass

    # 2. Search common system directories based on OS
    system = platform.system()
    font_dirs = []

    if system == "Windows":
        font_dirs.append(os.path.join(os.environ['WINDIR'], 'Fonts'))
    elif system == "Darwin":  # macOS
        font_dirs = ["/Library/Fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
    elif system == "Linux":
        font_dirs = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts")]

    # Normalize font name for search
    clean_name = font_name.lower().replace(" ", "")

    for d in font_dirs:
        if not os.path.exists(d): continue
        for root, _, files in os.walk(d):
            for file in files:
                if file.lower().endswith(('.ttf', '.otf')):
                    if clean_name in file.lower():
                        try:
                            return ImageFont.truetype(os.path.join(root, file), size)
                        except:
                            continue

    print(f"Warning: Could not find font '{font_name}'. Using default.")
    return ImageFont.load_default()


def get_user_input(prompt, default_val, value_type=str):
    user_val = input(f"{prompt} [Default: {default_val}]: ").strip()
    if not user_val: return default_val
    try:
        if value_type == bool: return user_val.lower() in ('y', 'yes', 'true', '1')
        return value_type(user_val)
    except:
        return default_val


# ================= CORE LOGIC =================

def interactive_menu(config):
    clear_screen()
    print("========================================")
    print("      BeReel Generator - Pro Mode       ")
    print("========================================")

    if get_user_input("Run with default settings?", "y", bool): return config

    print("\n--- Timing & Flow ---")
    config["start_padding"] = get_user_input("Start Padding (sec)", 2.0, float)
    config["end_padding"] = get_user_input("End Padding (sec)", 3.0, float)

    print("\n[Speed Modes]")
    print(" 1. Constant (Even pacing)")
    print(" 2. Ramp (Starts slow, speeds up in middle, slows down at end)")
    if get_user_input("Select Speed Mode", "1") == "2":
        config["speed_mode"] = "ramp"

    print("\n--- Overlay Settings ---")
    config["show_date"] = get_user_input("Show Date on images?", "y", bool)

    if config["show_date"]:
        # Font Selection
        config["font_name"] = get_user_input("Font Name (e.g., Arial, Impact, Roboto)", "arial")
        config["font_size"] = get_user_input("Font Size", 80, int)

        # Position
        print("\n[Text Position]")
        print(" 1. Bottom Center")
        print(" 2. Top Center")
        print(" 3. Middle")
        print(" 4. Bottom Left")
        pos_map = {"1": "bottom", "2": "top", "3": "middle", "4": "bottom_left"}
        config["text_position"] = pos_map.get(get_user_input("Select Position", "1"), "bottom")

        # Style
        print("\n[Text Style]")
        print(" 1. Smart (Auto Color)")
        print(" 2. Boxed (Black BG)")
        print(" 3. Simple (Shadow)")
        style_map = {"1": "smart", "2": "box", "3": "simple"}
        config["text_style"] = style_map.get(get_user_input("Select Style", "1"), "smart")

    return config


def calculate_durations(audio_path, num_images, config):
    """
    Calculates duration per slide based on song length, padding, and ramping mode.
    """
    print(f"Analyzing audio: {os.path.basename(audio_path)}...")
    y, sr = librosa.load(audio_path)
    song_duration = librosa.get_duration(y=y, sr=sr)

    # Calculate available time for the slideshow 'body'
    active_duration = song_duration - config["start_padding"] - config["end_padding"]
    if active_duration <= 0:
        active_duration = song_duration  # Fallback if padding is too huge

    durations = []

    if config["speed_mode"] == "constant":
        # Divide time evenly
        durations = [active_duration / num_images] * num_images

    elif config["speed_mode"] == "ramp":
        # Create a "U" shaped curve for duration (Longer at ends, shorter in middle)
        # Using a parabola: y = k * (x - center)^2 + min_duration

        # Normalize indices from -1 to 1
        x = np.linspace(-1, 1, num_images)

        # Curve function: higher at edges.
        # Base weight is 1.0 (middle), edges are 3.0 (3x slower)
        weights = 1 + (2 * x ** 2)

        # Normalize weights to sum to active_duration
        total_weight = np.sum(weights)
        durations = [(w / total_weight) * active_duration for w in weights]

    # Add padding to first and last
    durations[0] += config["start_padding"]
    durations[-1] += config["end_padding"]

    return durations


def get_text_position(w, h, text_w, text_h, pos_mode):
    """Calculates (x,y) coordinates based on position mode"""
    margin_y = 150  # Distance from top/bottom
    margin_x = 50

    if pos_mode == "top":
        return ((w - text_w) // 2, margin_y)
    elif pos_mode == "middle":
        return ((w - text_w) // 2, (h - text_h) // 2)
    elif pos_mode == "bottom_left":
        return (margin_x, h - text_h - margin_y)
    else:  # bottom center (default)
        return ((w - text_w) // 2, h - text_h - margin_y)


def process_image(image_path, config, date_text):
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGBA")
            target_size = config["resolution"]

            # 1. Resize & Crop
            img = ImageOps.fit(img, target_size, method=Image.Resampling.LANCZOS)

            # 2. Add Text
            if config["show_date"] and date_text:
                draw = ImageDraw.Draw(img)
                font = get_font(config["font_name"], config["font_size"])

                # Get text size
                bbox = draw.textbbox((0, 0), date_text, font=font)
                text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]

                # Get Position
                x, y = get_text_position(target_size[0], target_size[1], text_w, text_h, config["text_position"])

                # Define bounding areas
                text_xy = (x, y)
                box_xy = (x - 20, y - 10, x + text_w + 20, y + text_h + 10)

                # Apply Style
                if config["text_style"] == "box":
                    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                    d_ov = ImageDraw.Draw(overlay)
                    d_ov.rectangle(box_xy, fill=(0, 0, 0, 160))
                    img = Image.alpha_composite(img, overlay)
                    draw = ImageDraw.Draw(img)  # Refresh draw
                    fill_color = (255, 255, 255)

                elif config["text_style"] == "smart":
                    # Smart Color Detection
                    crop = img.crop((box_xy[0], box_xy[1], box_xy[2], box_xy[3]))
                    stat = ImageStat.Stat(crop.convert("L"))
                    # If bright background, use black text, else white
                    fill_color = (0, 0, 0) if stat.mean[0] > 128 else (255, 255, 255)

                else:  # Simple (Shadow)
                    shadow_color = (0, 0, 0)
                    draw.text((x + 5, y + 5), date_text, font=font, fill=shadow_color)
                    fill_color = (255, 255, 255)

                draw.text(text_xy, date_text, font=font, fill=fill_color)

            return np.array(img.convert("RGB"))

    except Exception as e:
        print(f"Error: {e}")
        return None


def find_audio_file():
    exts = ('.mp3', '.wav', '.flac', '.aac', '.m4a')
    for f in os.listdir(os.getcwd()):
        if f.lower().endswith(exts): return os.path.join(os.getcwd(), f)
    return None


def extract_date(filename):
    # Expects "YYYY-MM-DD" prefix
    return filename.split("_")[0] if len(filename) >= 10 and filename[4] == "-" else ""


# ================= MAIN =================

def create_bereel():
    # 1. Setup
    music_file = find_audio_file()
    if not music_file:
        print("Error: No music file found.")
        return

    config = interactive_menu(DEFAULT_CONFIG.copy())

    # 2. Get Images
    if not os.path.exists(config["input_folder"]):
        print("Error: Input folder not found.")
        return

    files = sorted(
        [f for f in os.listdir(config["input_folder"]) if f.lower().endswith(('jpg', 'png', 'webp', 'jpeg'))])
    if not files:
        print("No images found.")
        return

    # 3. Calculate Durations
    durations = calculate_durations(music_file, len(files), config)

    # 4. Generate
    clips = []
    print("\nGenerating clips...")
    for i, f in enumerate(files):
        path = os.path.join(config["input_folder"], f)
        img_arr = process_image(path, config, extract_date(f))

        if img_arr is not None:
            clips.append(ImageClip(img_arr).set_duration(durations[i]))

            # Progress bar
            p = int((i / len(files)) * 20)
            sys.stdout.write(f"\r[{'=' * p}{'-' * (20 - p)}] {i + 1}/{len(files)}")
            sys.stdout.flush()

    # 5. Export
    print("\nRendering video...")
    final = concatenate_videoclips(clips, method="compose")
    audio = AudioFileClip(music_file)
    final = final.set_audio(audio).set_duration(audio.duration)

    final.write_videofile(
        config["output_file"],
        fps=config["fps"],
        threads=6,
        codec="libx264",
        audio_codec="aac"
    )
    print("\nDone!")


if __name__ == "__main__":
    create_bereel()