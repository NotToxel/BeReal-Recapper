import os
import numpy as np
import librosa
from PIL import Image, ImageOps
from moviepy.editor import *

# =================CONFIGURATION=================
INPUT_FOLDER = os.path.join(os.getcwd(), "__combined")
OUTPUT_FILE = "BeReel_Recap.mp4"
TARGET_RESOLUTION = (1440, 1920)  # Fixed vertical resolution
FPS = 30
# If None, it will automatically find the first audio file in the folder
MANUAL_SONG_PATH = None


# ===============================================

def find_audio_file():
    """Finds the first supported audio file in the current directory."""
    if MANUAL_SONG_PATH and os.path.exists(MANUAL_SONG_PATH):
        return MANUAL_SONG_PATH

    audio_extensions = ('.mp3', '.wav', '.flac', '.aac', '.m4a', '.ogg')
    for file in os.listdir(os.getcwd()):
        if file.lower().endswith(audio_extensions):
            return os.path.join(os.getcwd(), file)
    return None


def resize_for_vertical_video(image_path, target_size):
    """
    Resizes and crops an image to fill 1440x1920 exactly (centering the content).
    """
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            # Smartly resize and crop to fill the box without distorting aspect ratio
            img_processed = ImageOps.fit(img, target_size, method=Image.Resampling.LANCZOS)
            return np.array(img_processed)
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None


def calculate_durations_to_fit_song(audio_path, num_images):
    """
    Calculates the duration for each image so that they fit exactly into the song.
    It attempts to snap image transitions to the nearest musical beat.
    """
    print(f"Analyzing song: {os.path.basename(audio_path)}...")

    # Load audio and get total duration
    y, sr = librosa.load(audio_path)
    song_duration = librosa.get_duration(y=y, sr=sr)

    # Get beat frames and convert to timestamps
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # Prepare cut points
    # We need 'num_images' segments, meaning 'num_images + 1' points (0 to end)
    # 1. Create mathematically perfect spacing (ignoring music)
    ideal_times = np.linspace(0, song_duration, num_images + 1)

    final_cut_times = [0.0]

    # 2. For each inner cut point, try to snap to the closest beat
    # If images are too fast (>2 images per second roughly), snapping looks bad/jittery,
    # so we only snap if the pace allows it.
    avg_duration = song_duration / num_images
    snap_to_beat = avg_duration > 0.4  # Only snap if slides are longer than 0.4s

    for i in range(1, len(ideal_times) - 1):
        target_time = ideal_times[i]

        if snap_to_beat and len(beat_times) > 0:
            # Find the beat timestamp closest to our ideal target time
            closest_beat = min(beat_times, key=lambda x: abs(x - target_time))

            # Only snap if the beat is reasonably close (within 30% of the interval)
            # This prevents a slide from becoming tiny or huge just to hit a beat
            if abs(closest_beat - target_time) < (avg_duration * 0.4):
                final_cut_times.append(closest_beat)
            else:
                final_cut_times.append(target_time)
        else:
            final_cut_times.append(target_time)

    final_cut_times.append(song_duration)

    # Calculate durations between points
    durations = []
    for i in range(len(final_cut_times) - 1):
        durations.append(final_cut_times[i + 1] - final_cut_times[i])

    return durations


def create_bereel():
    # 1. Setup
    print("--- Starting BeReel Generator ---")
    music_file = find_audio_file()

    if not os.path.exists(INPUT_FOLDER):
        print(f"Error: Folder '{INPUT_FOLDER}' not found.")
        return
    if not music_file:
        print("Error: No music file (.mp3, .wav, etc.) found in directory.")
        return

    # 2. Gather Images
    image_files = sorted([
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
    ])

    count = len(image_files)
    if count == 0:
        print("No images found in __combined folder.")
        return

    print(f"Found {count} images and music file '{os.path.basename(music_file)}'.")

    # 3. Calculate Timing
    # This ensures Video Length == Song Length exactly.
    durations = calculate_durations_to_fit_song(music_file, count)

    # 4. Build Video Clips
    clips = []
    print("Processing images...")

    for i, image_file in enumerate(image_files):
        image_path = os.path.join(INPUT_FOLDER, image_file)
        duration = durations[i]

        # Resize to fixed resolution
        img_array = resize_for_vertical_video(image_path, TARGET_RESOLUTION)

        if img_array is not None:
            # Create clip
            clip = ImageClip(img_array).set_duration(duration)
            clips.append(clip)

            # Simple progress log
            if i % 5 == 0:
                print(f"Processed {i}/{count} images...")

    # 5. Assemble and Export
    if clips:
        print("Concatenating video clips...")
        final_video = concatenate_videoclips(clips, method="compose")

        print("Adding audio...")
        audio = AudioFileClip(music_file)

        # Double check durations match (they should, but float rounding can vary slightly)
        final_video = final_video.set_audio(audio)

        # If the video calculated is slightly longer/shorter due to rounding,
        # trim to the exact audio length
        final_video = final_video.set_duration(audio.duration)

        print(f"Rendering {OUTPUT_FILE} ({final_video.duration:.2f}s)...")
        final_video.write_videofile(
            OUTPUT_FILE,
            fps=FPS,
            codec="libx264",
            audio_codec="aac",
            threads=6,
            preset="medium"
        )
        print("Success! Recap generated.")


if __name__ == "__main__":
    create_bereel()