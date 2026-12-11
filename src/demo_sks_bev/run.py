import argparse
import os
import cv2
import numpy as np

def images_demo(images_path: str):
    print(f"Running images_demo with path: {images_path}")


def video_demo(video_path: str):
    print(f"Running video_demo with path: {video_path}")


def live_demo(source: str):
    cam_source = int(source) if source.isdigit() else source
    print(f"Running live_demo with source: {cam_source}")

def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command", nargs="?", choices=["help"], help="Print help message")
    parser.add_argument("-h", "--help", action="store_true", help="Print help message")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("-i", "--images", type=str, help="Path to an image file or folder")
    group.add_argument("-v", "--videos", type=str, help="Path to a video file")
    group.add_argument(
        "-l", "--live",
        type=str,
        nargs="?",
        const="0",
        help="Camera index (default: 0) or stream URL",
    )

    args = parser.parse_args()
    if args.command == "help" or args.help or (
        args.images is None and args.videos is None and args.live is None
    ):
        parser.print_help()
        raise SystemExit(0)
    return args

if __name__ == "__main__":
    args = parse_args()
    if args.images is not None:
        images_demo(args.images)
    elif args.videos is not None:
        video_demo(args.videos)
    elif args.live is not None:
        live_demo(args.live)