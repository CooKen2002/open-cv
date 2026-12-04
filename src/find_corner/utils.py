import cv2

def display_image(window_title, image, wait=True, width = 540, height = 960):
    # 先创建窗口，再设置属性
    print(f"{window_title}", image.shape[:2])
    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
    cv2.resizeWindow(window_title, height, width)
    new_image = cv2.resize(image, (height, width))
    cv2.imshow(window_title, new_image)
    click = cv2.getWindowProperty(window_title, cv2.WND_PROP_AUTOSIZE)
    if click > -1:
        key = cv2.waitKey(0) if wait else cv2.waitKey(1)
        if key == ord("q"):
            cv2.destroyAllWindows()
            return False

    return True