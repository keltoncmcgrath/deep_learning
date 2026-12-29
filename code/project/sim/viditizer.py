import os
import cv2

class viditizer:
    def __init__(self, img_dir, vid_name, fps) -> None:
        # save inputs as variables
        self.img_dir = img_dir
        self.vid_name = vid_name
        self.fps = fps
        # get sorted image files
        imgs = [img for img in os.listdir(self.img_dir) if img.endswith('.png') or img.endswith('.jpg')]
        imgs.sort()
        # get image resolution
        frame = cv2.imread(os.path.join(self.img_dir, imgs[0]))
        height, width, _ = frame.shape
        # write video
        print(f"Saving images in '{self.img_dir}' to video file...")
        codec = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(self.vid_name, codec, self.fps, (width, height))
        for img in imgs:
            img_path = os.path.join(self.img_dir, img)
            frame = cv2.imread(img_path)
            video.write(frame)
        # release video writer
        video.release()
        print(f'Video was successfully saved to: {self.vid_name}')