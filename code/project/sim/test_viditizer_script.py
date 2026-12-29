from viditizer import viditizer

def main() -> None:
    # vars
    img_dir = "./vids/imgs"
    vid_name = "./vids/test.mp4"
    fps = 30
    # viditizer
    viditizer(img_dir, vid_name, fps)

if __name__ == "__main__":
    main()