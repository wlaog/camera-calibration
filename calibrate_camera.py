#!/usr/bin/env python3
import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
OUTPUT_NAME_ALIASES = {
    "无标签": "no_sign",
}


def imread_color(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_image(path, image):
    ext = Path(path).suffix or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def json_path(path):
    return Path(path).as_posix()


def output_name_for_camera(camera_name):
    return OUTPUT_NAME_ALIASES.get(camera_name, camera_name)


def parse_pattern(value):
    text = value.lower().replace(" ", "")
    if "x" not in text:
        raise argparse.ArgumentTypeError("pattern must look like 9x6")
    cols, rows = text.split("x", 1)
    return int(cols), int(rows)


def collect_images(image_dir):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(glob.glob(str(Path(image_dir) / ext)))
    return sorted(files)


def object_points_for_board(pattern_size, square_size):
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def find_corners(gray, pattern_size):
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
        if ok:
            return True, corners.astype(np.float32)

    classic_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, classic_flags)
    if not ok:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        0.001,
    )
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def candidate_patterns():
    candidates = [
        (9, 6),
        (8, 6),
        (11, 8),
        (10, 7),
        (7, 5),
        (6, 4),
        (12, 9),
    ]
    expanded = []
    for cols, rows in candidates:
        expanded.append((cols, rows))
        expanded.append((rows, cols))
    return list(dict.fromkeys(expanded))


def pick_pattern_automatically(image_files, max_probe_images=5):
    scores = {pattern: 0 for pattern in candidate_patterns()}
    probe_files = image_files[:max_probe_images]

    for path in probe_files:
        image = imread_color(path)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for pattern in scores:
            ok, _ = find_corners(gray, pattern)
            if ok:
                scores[pattern] += 1

    best_pattern, best_score = max(scores.items(), key=lambda item: item[1])
    if best_score == 0:
        raise RuntimeError(
            "Could not auto-detect the chessboard pattern. "
            "Pass it manually, for example: --pattern 9x6"
        )
    return best_pattern, best_score


def reprojection_errors(objpoints, imgpoints, rvecs, tvecs, camera_matrix, dist_coeffs):
    per_view = []
    total_sq_error = 0.0
    total_points = 0

    for objp, imgp, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(objp, rvec, tvec, camera_matrix, dist_coeffs)
        err = cv2.norm(imgp, projected, cv2.NORM_L2)
        n = len(projected)
        per_view.append(float(np.sqrt((err * err) / n)))
        total_sq_error += err * err
        total_points += n

    overall = float(np.sqrt(total_sq_error / total_points))
    return overall, per_view


def save_yaml(path, image_size, pattern_size, square_size, camera_matrix, dist_coeffs, rms, mean_error):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("pattern_cols", int(pattern_size[0]))
    fs.write("pattern_rows", int(pattern_size[1]))
    fs.write("square_size", float(square_size))
    fs.write("camera_matrix", camera_matrix)
    fs.write("distortion_coefficients", dist_coeffs)
    fs.write("rms", float(rms))
    fs.write("mean_reprojection_error_px", float(mean_error))
    fs.release()


def calibrate_one_camera(image_dir, out_dir, pattern, auto_pattern, square_size, show_failed):
    image_files = collect_images(image_dir)
    if not image_files:
        raise FileNotFoundError(f"No calibration images found in {image_dir}")

    out_dir = Path(out_dir)
    corners_dir = out_dir / "corners"
    failed_dir = out_dir / "failed"
    corners_dir.mkdir(parents=True, exist_ok=True)
    if show_failed:
        failed_dir.mkdir(parents=True, exist_ok=True)

    pattern_size = pattern
    if auto_pattern:
        pattern_size, score = pick_pattern_automatically(image_files)
        print(f"Auto pattern: {pattern_size[0]}x{pattern_size[1]} inner corners, detected in {score} probe images")

    objp = object_points_for_board(pattern_size, square_size)
    objpoints = []
    imgpoints = []
    used_files = []
    failed_files = []
    image_size = None

    for path in image_files:
        image = imread_color(path)
        if image is None:
            failed_files.append(path)
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        this_size = (gray.shape[1], gray.shape[0])
        if image_size is None:
            image_size = this_size
        elif this_size != image_size:
            raise ValueError(f"Image size changed: {path} has {this_size}, expected {image_size}")

        ok, corners = find_corners(gray, pattern_size)
        annotated = image.copy()
        cv2.drawChessboardCorners(annotated, pattern_size, corners if ok else None, ok)

        if ok:
            objpoints.append(objp.copy())
            imgpoints.append(corners)
            used_files.append(path)
            imwrite_image(corners_dir / Path(path).name, annotated)
            print(f"[OK]   {path}")
        else:
            failed_files.append(path)
            print(f"[MISS] {path}")
            if show_failed:
                imwrite_image(failed_dir / Path(path).name, annotated)

    if len(used_files) < 5:
        raise RuntimeError(
            f"Only {len(used_files)} valid images were detected. "
            "Use at least 10-20 well-spread views for a reliable calibration."
        )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        image_size,
        None,
        None,
    )
    mean_error, per_view_errors = reprojection_errors(
        objpoints,
        imgpoints,
        rvecs,
        tvecs,
        camera_matrix,
        dist_coeffs,
    )

    result = {
        "camera_name": Path(image_dir).name,
        "image_dir": json_path(image_dir),
        "image_size": {"width": image_size[0], "height": image_size[1]},
        "pattern_inner_corners": {"cols": pattern_size[0], "rows": pattern_size[1]},
        "square_size_m": square_size,
        "used_image_count": len(used_files),
        "failed_image_count": len(failed_files),
        "rms": float(rms),
        "mean_reprojection_error_px": mean_error,
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": dist_coeffs.reshape(-1).tolist(),
        "meta_json_cam_intrinsics_raw": camera_matrix.tolist(),
        "used_images": [json_path(path) for path in used_files],
        "failed_images": [json_path(path) for path in failed_files],
        "per_view_reprojection_error_px": per_view_errors,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    result_json_path = out_dir / "camera_calibration.json"
    yaml_path = out_dir / "camera_calibration.yaml"
    with result_json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)
        f.write("\n")
    save_yaml(yaml_path, image_size, pattern_size, square_size, camera_matrix, dist_coeffs, rms, mean_error)

    print()
    print(f"Image size: {image_size[0]}x{image_size[1]}")
    print(f"Pattern: {pattern_size[0]}x{pattern_size[1]} inner corners")
    print(f"Square size: {square_size} m")
    print(f"Used images: {len(used_files)} / {len(image_files)}")
    print(f"RMS: {rms:.6f}")
    print(f"Mean reprojection error: {mean_error:.6f} px")
    print("Camera matrix K:")
    print(camera_matrix)
    print("Distortion coefficients:")
    print(dist_coeffs.reshape(-1))
    print()
    print(f"Saved: {result_json_path}")
    print(f"Saved: {yaml_path}")
    print(f"Corner previews: {corners_dir}")

    return result


def camera_dirs_from_root(root_dir):
    root = Path(root_dir)
    dirs = [path for path in root.iterdir() if path.is_dir() and collect_images(path)]
    return sorted(dirs, key=lambda path: path.name)


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate one or more cameras from printed chessboard images."
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Single camera image directory. If omitted, batch mode runs on --root-dir.",
    )
    parser.add_argument(
        "--root-dir",
        default="mycamera",
        help="Root directory containing one subdirectory per camera. Used with --batch.",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Calibrate every image-containing subdirectory under --root-dir.",
    )
    parser.add_argument(
        "--pattern",
        default="9x6",
        type=parse_pattern,
        help="Inner-corner count as COLSxROWS, not square count. Default: 9x6.",
    )
    parser.add_argument(
        "--auto-pattern",
        action="store_true",
        help="Try common inner-corner counts and use the best detected pattern.",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=0.024,
        help="One chessboard square side length in meters. Default: 0.024 for 2.4 cm.",
    )
    parser.add_argument("--out-dir", default="calibration_output", help="Output directory.")
    parser.add_argument("--show-failed", action="store_true", help="Also save images where corners were not found.")
    args = parser.parse_args()

    batch_mode = args.batch or args.image_dir is None
    if batch_mode:
        camera_dirs = camera_dirs_from_root(args.root_dir)
        if not camera_dirs:
            raise FileNotFoundError(f"No camera subdirectories with images found in {args.root_dir}")

        summary = {
            "root_dir": json_path(args.root_dir),
            "square_size_m": args.square_size,
            "camera_count": len(camera_dirs),
            "cameras": [],
        }

        for index, image_dir in enumerate(camera_dirs, start=1):
            print()
            print(f"=== [{index}/{len(camera_dirs)}] Calibrating {image_dir.name} ===")
            camera_out_dir = Path(args.out_dir) / output_name_for_camera(image_dir.name)
            try:
                result = calibrate_one_camera(
                    image_dir=image_dir,
                    out_dir=camera_out_dir,
                    pattern=args.pattern,
                    auto_pattern=args.auto_pattern,
                    square_size=args.square_size,
                    show_failed=args.show_failed,
                )
                summary["cameras"].append(
                    {
                        "camera_name": result["camera_name"],
                        "status": "ok",
                        "image_size": result["image_size"],
                        "used_image_count": result["used_image_count"],
                        "failed_image_count": result["failed_image_count"],
                        "rms": result["rms"],
                        "mean_reprojection_error_px": result["mean_reprojection_error_px"],
                        "camera_matrix": result["camera_matrix"],
                        "distortion_coefficients": result["distortion_coefficients"],
                        "result_json": json_path(camera_out_dir / "camera_calibration.json"),
                    }
                )
            except Exception as exc:
                print(f"[ERROR] {image_dir}: {exc}")
                summary["cameras"].append(
                    {
                        "camera_name": image_dir.name,
                        "status": "error",
                        "error": str(exc),
                    }
                )

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "batch_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=True)
            f.write("\n")

        ok_count = sum(1 for item in summary["cameras"] if item["status"] == "ok")
        print()
        print(f"Batch finished: {ok_count}/{len(camera_dirs)} cameras calibrated")
        print(f"Saved summary: {summary_path}")
        return

    image_dir = args.image_dir
    out_dir = Path(args.out_dir)
    if out_dir.name == "calibration_output":
        out_dir = out_dir / Path(image_dir).name

    calibrate_one_camera(
        image_dir=image_dir,
        out_dir=out_dir,
        pattern=args.pattern,
        auto_pattern=args.auto_pattern,
        square_size=args.square_size,
        show_failed=args.show_failed,
    )


if __name__ == "__main__":
    main()
