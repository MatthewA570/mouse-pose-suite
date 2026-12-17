from mouse_pose_suite.common.torch_compat import load_model as YOLO

if __name__ == '__main__':
    model = YOLO("yolo26x-pose.pt")
    train_results = model.train(
        data="MARS/mouse-pose.yaml",
        epochs=200,
        imgsz=640,
        device="0",
        batch=16,
        workers=4,
    )
