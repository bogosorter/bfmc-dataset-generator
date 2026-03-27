import cv2
import os

INPUT_PATH = 'source-videos'
OUTPUT_PATH = 'backgrounds'

# Open all videos in the source folder

for filename in os.listdir(INPUT_PATH):
    if filename.endswith('.mp4') or filename.endswith('.avi'):
        video_path = os.path.join(INPUT_PATH, filename)
        cap = cv2.VideoCapture(video_path)

        # Extract frames from the video
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % 30 == 0:  # Save every 30th frame to reduce the number of images
                # Save the frame as an image
                output_filename = f"{os.path.splitext(filename)[0]}_frame_{frame_count}.jpg"
                output_path = os.path.join(OUTPUT_PATH, output_filename)
                cv2.imwrite(output_path, frame)

            frame_count += 1

        cap.release()
