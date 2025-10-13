#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import sys

import logging
import csv

logging.basicConfig(level=logging.DEBUG)  # Reconfigure logging

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
import math
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Optional


from collections import Counter
from collections import defaultdict

PRINT_TENSOR_VALUES = False


def get_unique_indices_jit_safe(input_tensor: torch.Tensor) -> torch.Tensor:
    sorted_vals, sorted_idx = torch.sort(input_tensor)
    diff = sorted_vals[1:] != sorted_vals[:-1]
    mask = torch.cat([torch.tensor([True], device=diff.device), diff])
    return sorted_idx[mask]


def tensor_debug_print(name, tensor, print_tensor=False):
    """Logs the size of the tensor, and optionally its values."""
    if PRINT_TENSOR_VALUES or print_tensor:
        logging.debug(f"{name} size: {tensor.size()}, values: {tensor}")
    else:
        logging.debug(f"{name} size: {tensor.size()}")


def tensor_distribution_debug_print(
    name,
    tensor,
    percentiles=(0, 25, 50, 75, 100),
    per_dim=True,
):
    """
    Logs statistical distribution info of a tensor.

    Args:
        name (str): Name of the tensor for logging.
        tensor (torch.Tensor): The tensor to analyze.
        percentiles (tuple): Percentiles to print.
        per_dim (bool): If True and tensor is 2D, logs stats for each dimension separately.
    """
    if not isinstance(tensor, torch.Tensor):
        logging.debug(f"{name}: not a tensor.")
        return

    if tensor.numel() == 0:
        logging.debug(f"{name} is empty.")
        return

    if per_dim and tensor.ndim == 2:
        for i in range(tensor.shape[1]):
            sub_tensor = tensor[:, i]
            tensor_distribution_debug_print(
                f"{name}[dim {i}]", sub_tensor, percentiles=percentiles, per_dim=False
            )
        return

    stats = {
        "min": tensor.min().item(),
        "max": tensor.max().item(),
    }

    # Compute mean and std only for float/complex types
    if tensor.is_floating_point() or torch.is_complex(tensor):
        stats["mean"] = tensor.mean().item()
        stats["std"] = tensor.std().item()
    else:
        stats["mean"] = "N/A"
        stats["std"] = "N/A"

    summary = (
        f"{name} stats: shape={tuple(tensor.shape)}, "
        f"min={stats['min']}, max={stats['max']}, "
        f"mean={stats['mean']}, std={stats['std']}"
    )

    # Percentiles (convert to float just for this part)
    if percentiles:
        q = torch.quantile(
            tensor.flatten().float(),
            torch.tensor([p / 100 for p in percentiles], device=tensor.device),
        )
        summary += ", percentiles=" + str(["{:.4f}".format(x.item()) for x in q])

    logging.debug(summary)


def assert_sorted(tensor):
    assert torch.all(
        tensor[:-1] <= tensor[1:]
    ), f"Tensor is not sorted. Size: {tensor.size()}, Values: {tensor}"


@dataclass
class VoxelGaussianArray:
    combined_hash: torch.Tensor
    root_voxel_hash: torch.Tensor  # Shape: (N, 3)
    relative_position_index_hash: torch.Tensor
    nearest_voxel_levels: torch.Tensor  # Shape: (N,)
    voxel_based_translations: torch.Tensor  # Shape: (N, 3)
    voxel_based_scales: torch.Tensor  # Shape: (N,)
    color: torch.Tensor  # Shape: (N, C)
    opacity: torch.Tensor
    parent_hashes: torch.Tensor
    children_hashes: torch.Tensor
    lod_pixel: torch.Tensor
    lod_visible: torch.Tensor
    lod_visible_counter: torch.Tensor

    def __init__(self):
        # Default empty initialization
        self.combined_hash = torch.empty(0, dtype=torch.long, device="cuda")
        self.root_voxel_hash = torch.empty(0, dtype=torch.long, device="cuda")
        self.relative_position_index_hash = torch.empty(
            0, dtype=torch.long, device="cuda"
        )
        self.nearest_voxel_levels = torch.empty(0, dtype=torch.long, device="cuda")
        self.voxel_based_translations = torch.empty(
            0, dtype=torch.float32, device="cuda"
        )
        self.voxel_based_scales = torch.empty(0, dtype=torch.float32, device="cuda")
        self.color = torch.empty(
            (0, 3), dtype=torch.float32, device="cuda"
        )  # Assuming C=3
        self.opacity = torch.empty(0, dtype=torch.float32, device="cuda")
        self.parent_hashes = torch.empty(0, dtype=torch.long, device="cuda")
        self.children_hashes = torch.empty((0, 8), dtype=torch.long, device="cuda")
        self.lod_pixel = torch.empty(0, dtype=torch.float32, device="cuda")
        self.lod_visible = torch.empty(0, dtype=torch.bool, device="cuda")
        self.lod_visible_counter = torch.empty(0, dtype=torch.long, device="cuda")

    @classmethod
    def from_tensors(
        cls,
        combined_hash: torch.Tensor,
        root_voxel_hash: torch.Tensor,
        relative_position_index_hash: torch.Tensor,
        nearest_voxel_levels: torch.Tensor,
        voxel_based_translations: torch.Tensor,
        voxel_based_scales: torch.Tensor,
        color: torch.Tensor,
        opacity: torch.Tensor,
        parent_hashes: torch.Tensor,
        children_hashes: torch.Tensor,
        lod_pixel: torch.Tensor,
        lod_visible: torch.Tensor,
        lod_visible_counter: torch.Tensor,
    ):
        # Initialize using the provided tensors
        instance = cls()  # Create an empty instance
        instance.combined_hash = combined_hash
        instance.root_voxel_hash = root_voxel_hash
        instance.relative_position_index_hash = relative_position_index_hash
        instance.nearest_voxel_levels = nearest_voxel_levels
        instance.voxel_based_translations = voxel_based_translations
        instance.voxel_based_scales = voxel_based_scales
        instance.color = color
        instance.opacity = opacity
        instance.parent_hashes = parent_hashes
        instance.children_hashes = children_hashes
        instance.lod_pixel = lod_pixel
        instance.lod_visible = lod_visible
        instance.lod_visible_counter = lod_visible_counter
        return instance

    def assert_same_dimension(self):
        num_size = self.combined_hash.size(0)
        assert num_size == self.root_voxel_hash.size(
            0
        ), "Mismatch: combined_hash and root_voxel_hash have different sizes."
        assert num_size == self.relative_position_index_hash.size(
            0
        ), "Mismatch: combined_hash and relative_position_index_hash have different sizes."
        assert num_size == self.nearest_voxel_levels.size(
            0
        ), "Mismatch: combined_hash and nearest_voxel_levels have different sizes."
        assert num_size == self.voxel_based_translations.size(
            0
        ), "Mismatch: combined_hash and voxel_based_translations have different sizes."
        assert num_size == self.voxel_based_scales.size(
            0
        ), "Mismatch: combined_hash and voxel_based_scales have different sizes."
        assert num_size == self.color.size(
            0
        ), "Mismatch: combined_hash and opacity have different sizes."
        assert num_size == self.opacity.size(0), (
            f"Mismatch: combined_hash size={num_size}, "
            f"opacity size={self.opacity.size(0)}"
        )
        assert num_size == self.parent_hashes.size(
            0
        ), "Mismatch: combined_hash and parent_hash have different sizes."
        assert num_size == self.children_hashes.size(
            0
        ), "Mismatch: combined_hash and children_hashes have different sizes."
        assert num_size == self.lod_pixel.size(
            0
        ), "Mismatch: combined_hash and children_hashes have different sizes."
        assert num_size == self.lod_visible.size(
            0
        ), "Mismatch: combined_hash and children_hashes have different sizes."
        assert num_size == self.lod_visible_counter.size(
            0
        ), "Mismatch: combined_hash and children_hashes have different sizes."

    def assert_not_empty(self):
        assert self.combined_hash.size(0) != 0
        assert self.root_voxel_hash.size(0) != 0
        assert self.relative_position_index_hash.size(0) != 0
        assert self.nearest_voxel_levels.size(0) != 0
        assert self.voxel_based_translations.size(0) != 0
        assert self.voxel_based_scales.size(0) != 0
        assert self.color.size(0) != 0
        assert self.opacity.size(0) != 0
        assert self.parent_hashes.size(0) != 0
        assert self.children_hashes.size(0) != 0
        assert self.lod_pixel.size(0) != 0
        assert self.lod_visible.size(0) != 0
        assert self.lod_visible_counter.size(0) != 0

    def assert_is_valid(self):
        self.assert_not_empty()
        self.assert_same_dimension()

    def print_hash(self):
        try:
            tensor_debug_print("combined_hash", self.combined_hash)
        except Exception as e:
            logging.error(f"Error formatting combined_hash: {e}")
            tensor_debug_print("combined_hash raw", self.combined_hash)

        try:
            tensor_debug_print("parent_hashes", self.parent_hashes)
        except Exception as e:
            logging.error(f"Error formatting parent_hashes: {e}")
            tensor_debug_print("parent_hashes raw", self.parent_hashes)

        try:
            tensor_debug_print("children_hashes", self.children_hashes)
        except Exception as e:
            logging.error(f"Error formatting children_hashes: {e}")
            tensor_debug_print("children_hashes raw", self.children_hashes)

    def print_size(self):
        """
        Logs the size of each attribute in the object. If any attribute raises an error during formatting, it logs the error and its raw value.
        """
        attributes = [
            "combined_hash",
            "root_voxel_hash",
            "relative_position_index_hash",
            "nearest_voxel_levels",
            "voxel_based_translations",
            "voxel_based_scales",
            "color",
            "opacity",
            "parent_hashes",
            "children_hashes",
            "lod_pixel",
            "lod_visible",
            "lod_visible_counter",
        ]

        logging.debug(f"========== Print the size ==========")
        for attr in attributes:
            try:
                value = getattr(self, attr)
                logging.debug(f"attributes {attr}, {value.size()}")
            except Exception as e:
                logging.error(f"Error formatting {attr}: {e}")
                logging.error(f"{attr} raw: {value}")

    def has_children_per_gaussian(self) -> torch.Tensor:
        """
        Returns a boolean tensor of shape (N,) indicating, for each gaussian,
        whether it has at least one child.

        A gaussian is considered to have a child if any entry in its corresponding row
        of 'children_hashes' is not -1.

        Returns:
            torch.Tensor: A 1D boolean tensor of length N.
        """
        return (self.children_hashes != -1).any(dim=1)

    def save_per_level_plys(self, debug_output_path):
        """
        Save separate PLY files per voxel level.
        Points with children are brighter.
        Points without children are darker.

        Args:
            debug_output_path (str): Directory to save PLY files.
        """
        positions = self.voxel_based_translations.cpu().numpy()
        levels = self.nearest_voxel_levels.cpu().numpy()
        children_counts = (self.children_hashes != -1).sum(dim=1).cpu().numpy()

        unique_levels = np.unique(levels)
        cmap = plt.get_cmap("plasma")

        os.makedirs(debug_output_path, exist_ok=True)

        for level in unique_levels:
            mask = levels == level

            positions_level = positions[mask]
            children_level = children_counts[mask]

            normalized_level = level / unique_levels.max()
            r_base, g_base, b_base, _ = cmap(normalized_level)
            r_base = int(r_base * 255)
            g_base = int(g_base * 255)
            b_base = int(b_base * 255)

            output_path = os.path.join(debug_output_path, f"level_{int(level)}.ply")

            if os.path.exists(output_path):
                os.remove(output_path)

            num_points = positions_level.shape[0]
            print(f"Saving {num_points} points to {output_path}")

            with open(output_path, "w") as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"element vertex {num_points}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
                f.write("end_header\n")

                for pos, child_count in zip(positions_level, children_level):
                    # Apply contrast adjustment
                    contrast_shift = 60  # Stronger contrast than 30
                    if child_count > 0:
                        # Brighter
                        r = np.clip(r_base + contrast_shift, 0, 255)
                        g = np.clip(g_base + contrast_shift, 0, 255)
                        b = np.clip(b_base + contrast_shift, 0, 255)
                    else:
                        # Darker
                        r = np.clip(r_base - contrast_shift, 0, 255)
                        g = np.clip(g_base - contrast_shift, 0, 255)
                        b = np.clip(b_base - contrast_shift, 0, 255)

                    f.write(
                        "{:.6f} {:.6f} {:.6f} {} {} {}\n".format(
                            float(pos[0]),
                            float(pos[1]),
                            float(pos[2]),
                            int(r),
                            int(g),
                            int(b),
                        )
                    )

    def save_lod_visible_per_level_plys(self, debug_output_path):
        """
        Save separate PLY files per voxel level for points where LOD mask is True.
        Points with children are brighter; points without are darker.
        """
        os.makedirs(debug_output_path, exist_ok=True)

        # Ensure boolean CPU numpy mask
        lod_mask = self.lod_visible.bool().squeeze()
        lod_mask_np = lod_mask.detach().cpu().numpy().astype(bool)

        if lod_mask_np.size == 0 or not np.any(lod_mask_np):
            print("No visible points in LOD mask; nothing to write.")
            return

        # Slice everything with the same mask
        positions = self.voxel_based_translations[lod_mask].detach().cpu().numpy()
        levels = self.nearest_voxel_levels[lod_mask].detach().cpu().numpy()
        children_counts = (
            (self.children_hashes != -1).sum(dim=1)[lod_mask].detach().cpu().numpy()
        )

        unique_levels = np.unique(levels)
        if unique_levels.size == 0:
            print("No levels present in visible subset; nothing to write.")
            return

        cmap = plt.get_cmap("plasma")
        level_max = unique_levels.max() if unique_levels.max() != 0 else 1  # avoid /0

        for level in unique_levels:
            mask = levels == level
            if not np.any(mask):
                continue

            positions_level = positions[mask]
            children_level = children_counts[mask]

            normalized_level = float(level) / float(level_max)
            r_base, g_base, b_base, _ = cmap(normalized_level)
            r_base = int(r_base * 255)
            g_base = int(g_base * 255)
            b_base = int(b_base * 255)

            output_path = os.path.join(
                debug_output_path, f"lod_visible_level_{int(level)}.ply"
            )
            if os.path.exists(output_path):
                os.remove(output_path)

            num_points = positions_level.shape[0]
            print(f"Saving {num_points} points to {output_path}")

            with open(output_path, "w") as f:
                f.write("ply\n")
                f.write("format ascii 1.0\n")
                f.write(f"element vertex {num_points}\n")
                f.write("property float x\n")
                f.write("property float y\n")
                f.write("property float z\n")
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
                f.write("end_header\n")

                contrast_shift = 60
                for pos, child_count in zip(positions_level, children_level):
                    if child_count > 0:
                        r = np.clip(r_base + contrast_shift, 0, 255)
                        g = np.clip(g_base + contrast_shift, 0, 255)
                        b = np.clip(b_base + contrast_shift, 0, 255)
                    else:
                        r = np.clip(r_base - contrast_shift, 0, 255)
                        g = np.clip(g_base - contrast_shift, 0, 255)
                        b = np.clip(b_base - contrast_shift, 0, 255)

                    f.write(
                        "{:.6f} {:.6f} {:.6f} {} {} {}\n".format(
                            float(pos[0]),
                            float(pos[1]),
                            float(pos[2]),
                            int(r),
                            int(g),
                            int(b),
                        )
                    )

    def count_and_save_children(
        self, debug_output_path, print_to_console=False
    ) -> None:
        """
        Generates two sets of histograms:
        1. All Gaussians
        2. Only lod_visible Gaussians

        Each includes:
        - Histogram of children counts
        - Histogram of lod_visible_counter per child count

        If print_to_console=True, print both reports to console.
        If False, save to CSVs.
        """

        def process_subset(
            counts, levels, lod_visible_counts, label_prefix, print_to_console
        ):
            max_visible = lod_visible_counts.max().item()
            unique_levels = torch.unique(levels)

            if not print_to_console:
                os.makedirs(debug_output_path, exist_ok=True)
                children_csv_path = os.path.join(
                    debug_output_path, label_prefix + "children_histogram.csv"
                )
                visible_csv_path = os.path.join(
                    debug_output_path, label_prefix + "visible_counter_histogram.csv"
                )

                write_children_header = (
                    not os.path.exists(children_csv_path)
                    or os.path.getsize(children_csv_path) == 0
                )
                write_visible_header = (
                    not os.path.exists(visible_csv_path)
                    or os.path.getsize(visible_csv_path) == 0
                )

                f1 = open(children_csv_path, "a", newline="")
                f2 = open(visible_csv_path, "a", newline="")
                children_writer = csv.writer(f1)
                visible_writer = csv.writer(f2)

                if write_children_header:
                    children_writer.writerow(
                        ["Level", "Total_Gaussians"]
                        + [f"Children_{i}" for i in range(9)]
                    )
                if write_visible_header:
                    visible_writer.writerow(
                        [
                            "Level",
                            "Children_Count",
                            "Bin_0_[0]",
                            "Bin_1_[1-100]",
                            "Bin_2_[101-200]",
                            "Bin_3_[201-300]",
                            f"Bin_4_[301-{max_visible - 1}]",
                            f"Bin_5_[{max_visible}]",
                        ]
                    )
            else:
                f1 = f2 = children_writer = visible_writer = None

            for level in unique_levels:
                level_mask = levels == level
                level_counts = counts[level_mask]
                level_visible = lod_visible_counts[level_mask]
                total = level_mask.sum().item()

                child_hist = torch.bincount(level_counts, minlength=9).tolist()

                if print_to_console:
                    logging.debug(
                        f"[{label_prefix}] Level {level.item()}, Total Gaussians: {total}"
                    )
                    logging.debug(f"[{label_prefix}] Children histogram: {child_hist}")
                else:
                    children_writer.writerow([level.item(), total] + child_hist)

                for child_count in range(9):
                    child_mask = level_counts == child_count
                    if not child_mask.any():
                        continue

                    vis_vals = level_visible[child_mask]
                    bin_counts = [0] * 6
                    for v in vis_vals.tolist():
                        if v == 0:
                            bin_counts[0] += 1
                        elif 1 <= v <= 100:
                            bin_counts[1] += 1
                        elif 101 <= v <= 200:
                            bin_counts[2] += 1
                        elif 201 <= v <= 300:
                            bin_counts[3] += 1
                        elif 301 <= v < max_visible:
                            bin_counts[4] += 1
                        elif v == max_visible:
                            bin_counts[5] += 1

                    if print_to_console:
                        logging.debug(
                            f"[{label_prefix}] Level {level.item()}, Child count {child_count}, Visible bins: {bin_counts}"
                        )
                    else:
                        visible_writer.writerow(
                            [level.item(), child_count] + bin_counts
                        )

            if not print_to_console:
                f1.close()
                f2.close()

        # Base data
        counts_all = (self.children_hashes != -1).sum(dim=1)
        levels_all = self.nearest_voxel_levels
        lod_visible_counts_all = self.lod_visible_counter

        # lod_visible-only subset
        visible_mask = self.lod_visible
        counts_visible = counts_all[visible_mask]
        levels_visible = levels_all[visible_mask]
        lod_visible_counts_visible = lod_visible_counts_all[visible_mask]

        # Process both: all data and lod_visible-only
        process_subset(
            counts_all, levels_all, lod_visible_counts_all, "", print_to_console
        )
        process_subset(
            counts_visible,
            levels_visible,
            lod_visible_counts_visible,
            "lod_visible_",
            print_to_console,
        )

    def set_viewpoint_camera_and_target_lod_pixel(
        self, viewpoint_camera, target_lod_pixel
    ):
        self.viewpoint_camera = viewpoint_camera
        self.target_lod_pixel = target_lod_pixel

    def update_lod_pixel(self, viewpoint_camera):
        image_height = int(viewpoint_camera.image_height)
        image_width = int(viewpoint_camera.image_width)
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
        campos = viewpoint_camera.camera_center
        unit_pixel = min(image_height / tanfovy, image_width / tanfovx)
        # logging.debug(f"image_height{image_height}")
        # logging.debug(f"image_width{image_width}")
        # logging.debug(f"unit_pixel{unit_pixel}")

        # logging.debug(f"campos{campos}")
        # tensor_debug_print(
        #     "voxel_based_translations", self.voxel_based_translations, True
        # )

        abs_dis_voxel_cam = torch.norm(self.voxel_based_translations - campos, dim=1)

        scales = self.voxel_based_scales.squeeze(1)
        # tensor_debug_print("self.voxel_based_scales", self.voxel_based_scales, True)
        # tensor_debug_print("scales", scales, True)
        abs_dis_voxel_cam = torch.max(abs_dis_voxel_cam, scales / 2)
        # tensor_debug_print("abs_dis_voxel_cam", abs_dis_voxel_cam, True)

        voxel_tanfov = scales / abs_dis_voxel_cam * 2
        self.lod_pixel = voxel_tanfov * unit_pixel

        # tensor_debug_print("self.lod_pixel", self.lod_pixel, True)

        # tensor_distribution_debug_print("self.lod_pixel", self.lod_pixel, per_dim=True)

    def debug_print_camera(self, viewpoint_camera, tag="cam"):
        W2V_raw = viewpoint_camera.world_view_transform
        W2V = W2V_raw.detach().float().cpu()

        # 打印矩阵本体
        torch.set_printoptions(precision=6, sci_mode=False)
        print(f"[{tag}] world_view_transform shape={tuple(W2V.shape)}")
        print(W2V.numpy())

        # 粗判：行/列 布局（看平移在最后一行还是最后一列更“像”）
        t_col = torch.linalg.norm(W2V[:3, 3])
        t_row = torch.linalg.norm(W2V[3, :3])
        layout = (
            "row-major (row-vector/right-mul)"
            if t_row > t_col * 2
            else "col-major (col-vector/left-mul)"
        )
        print(
            f"[{tag}] layout guess: {layout} | ||t_col||={t_col:.6f}, ||t_row||={t_row:.6f}"
        )

        # 计算逆矩阵
        W2V_inv = torch.linalg.inv(W2V)

        # 拿相机中心（世界坐标）两种索引方式都取一下看哪个像
        cam_center_world_row = W2V_inv[3, :3]
        cam_center_world_col = W2V_inv[:3, 3]
        print(f"[{tag}] camera center (row idx): {cam_center_world_row.numpy()}")
        print(f"[{tag}] camera center (col idx): {cam_center_world_col.numpy()}")

        # 让“世界相机中心”去相机坐标：哪种乘法/方向更接近(0,0,0)?
        c_h_row = torch.cat([cam_center_world_row, torch.tensor([1.0])])
        c_h_col = torch.cat([cam_center_world_col, torch.tensor([1.0])])

        # 四种候选：M 视为 w2v 或 c2w，行乘或列乘
        err_col_w2v = torch.linalg.norm((W2V @ c_h_col)[:3])  # 列乘, 直接 W2V
        err_row_w2v = torch.linalg.norm((c_h_row @ W2V)[:3])  # 行乘, 直接 W2V
        err_col_c2w = torch.linalg.norm((W2V_inv @ c_h_col)[:3])  # 列乘, 用 inv
        err_row_c2w = torch.linalg.norm((c_h_row @ W2V_inv)[:3])  # 行乘, 用 inv

        errs = torch.tensor([err_col_w2v, err_row_w2v, err_col_c2w, err_row_c2w])
        modes = [
            "col * W2V (assume W2V=w2v)",
            "row * W2V (assume W2V=w2v)",
            "col * inv(W2V) (assume W2V=c2w)",
            "row * inv(W2V) (assume W2V=c2w)",
        ]
        best = int(torch.argmin(errs))
        for i, e in enumerate(errs):
            print(f"[{tag}] mode[{i}] {modes[i]} -> ||cam_center||={e:.6f}")
        print(f"[{tag}] ==> recommended mode: {modes[best]} (min norm)")

        # 再用一个世界点做 sanity check（比如世界原点）
        Pw = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=W2V.dtype)
        col_w2v = (W2V @ Pw.T).T
        row_w2v = Pw @ W2V
        col_c2w = (W2V_inv @ Pw.T).T
        row_c2w = Pw @ W2V_inv
        print(f"[{tag}] Pw=[0,0,0,1] -> col*W2V  : {col_w2v.numpy()}")
        print(f"[{tag}] Pw=[0,0,0,1] -> row*W2V  : {row_w2v.numpy()}")
        print(f"[{tag}] Pw=[0,0,0,1] -> col*inv  : {col_c2w.numpy()}")
        print(f"[{tag}] Pw=[0,0,0,1] -> row*inv  : {row_c2w.numpy()}")

        # 小结：打印这帧推荐的“世界->相机”变换实现方式
        if best == 0:
            rec = "cam = (W2V @ hom.T).T   # 列向量左乘；W2V 已是 w2v"
        elif best == 1:
            rec = "cam = hom @ W2V        # 行向量右乘；W2V 已是 w2v"
        elif best == 2:
            rec = "cam = (inv(W2V) @ hom.T).T   # 列向量左乘；W2V 是 c2w，用逆"
        else:
            rec = "cam = hom @ inv(W2V)         # 行向量右乘；W2V 是 c2w，用逆"
        print(f"[{tag}] use this for world->camera: {rec}")

    def frustum_mask_spheres(
        self,
        viewpoint_camera,
        voxel_translation: torch.Tensor,
        voxel_scales: torch.Tensor,
    ) -> torch.Tensor:
        """
        屏幕矩形裁剪（row-major 版，与 3DGS 原仓库统一）:
        - 世界点用行向量右乘 world_view_transform
        - 投影到像素 (u,v)，半径 -> 像素半径
        - 判断是否和屏幕矩形相交
        """

        device = voxel_translation.device
        dtype = voxel_translation.dtype
        N = voxel_translation.shape[0]

        # --- 统一 scale 形状到 (N,) ---
        vs = voxel_scales
        if vs.ndim == 2 and vs.shape[1] == 1:
            vs = vs.squeeze(1)
        elif vs.ndim == 2 and vs.shape[1] == 3:
            vs = vs.max(dim=1).values
        else:
            vs = vs.view(-1)
        vs = vs.to(device=device, dtype=dtype)

        # --- 世界 -> 相机 (行向量右乘) ---
        W2V = viewpoint_camera.world_view_transform.to(
            device=device, dtype=dtype
        )  # row-major
        ones = torch.ones((N, 1), dtype=dtype, device=device)
        hom = torch.cat([voxel_translation, ones], dim=1)  # (N,4)
        cam = hom @ W2V  # (N,4)
        x, y, z = cam[:, 0], cam[:, 1], cam[:, 2]

        # --- 深度（3DGS 里约定 -Z 前向） ---
        # zf = (-z).clamp_min(torch.finfo(dtype).eps)
        zf = (z).clamp_min(torch.finfo(dtype).eps)

        # --- 相机内参 ---
        if hasattr(viewpoint_camera, "fx") and hasattr(viewpoint_camera, "fy"):
            fx = torch.as_tensor(float(viewpoint_camera.fx), device=device, dtype=dtype)
            fy = torch.as_tensor(float(viewpoint_camera.fy), device=device, dtype=dtype)
        else:
            fovx = float(viewpoint_camera.FoVx)
            fovy = float(viewpoint_camera.FoVy)
            fx = torch.as_tensor(
                viewpoint_camera.image_width
                / (
                    2.0
                    * torch.tan(torch.tensor(0.5 * fovx, device=device, dtype=dtype))
                ),
                device=device,
                dtype=dtype,
            )
            fy = torch.as_tensor(
                viewpoint_camera.image_height
                / (
                    2.0
                    * torch.tan(torch.tensor(0.5 * fovy, device=device, dtype=dtype))
                ),
                device=device,
                dtype=dtype,
            )

        cx = torch.as_tensor(
            getattr(viewpoint_camera, "cx", viewpoint_camera.image_width * 0.5),
            device=device,
            dtype=dtype,
        )
        cy = torch.as_tensor(
            getattr(viewpoint_camera, "cy", viewpoint_camera.image_height * 0.5),
            device=device,
            dtype=dtype,
        )
        W = torch.as_tensor(viewpoint_camera.image_width, device=device, dtype=dtype)
        H = torch.as_tensor(viewpoint_camera.image_height, device=device, dtype=dtype)

        # --- 投影到像素 ---
        u = fx * (x / zf) + cx
        v = fy * (y / zf) + cy

        # --- 半径 -> 像素半径 ---
        fmax = torch.maximum(fx, fy)
        rpx = fmax * (vs / zf)

        # --- 矩形裁剪 ---
        in_front = (zf + vs) > torch.finfo(dtype).eps
        hit_x = (u + rpx) >= 0.0
        hit_x &= (u - rpx) < W
        hit_y = (v + rpx) >= 0.0
        hit_y &= (v - rpx) < H

        return in_front & hit_x & hit_y

    def update_lod_visible(self, max_voxel_level):
        # logging.debug("----- update_lod_visible ----------")
        # Update per-voxel LOD pixel value
        self.update_lod_pixel(self.viewpoint_camera)

        # Boolean masks (all tensors on GPU)
        has_children_mask = self.has_children_per_gaussian()  # Shape: (N,) bool
        # tensor_debug_print("has_children_mask", has_children_mask)

        self_lod_pixel_mask = self.lod_pixel > self.target_lod_pixel  # Shape: (N,) bool
        # tensor_debug_print("self_lod_pixel_mask", self_lod_pixel_mask)

        child_lod_pixel_mask = (
            self.lod_pixel / 2
        ) > self.target_lod_pixel  # Shape: (N,) bool
        # tensor_debug_print("child_lod_pixel_mask", child_lod_pixel_mask)

        # Initialize lod_visible as all False, shape (N,)
        N = self.voxel_based_scales.size(0)
        self.lod_visible = torch.zeros(
            N, dtype=torch.bool, device=self.voxel_based_scales.device
        )

        in_frustum_mask = self.frustum_mask_spheres(
            self.viewpoint_camera,
            self.voxel_based_translations,
            self.voxel_based_scales,
        )

        # Start with voxels at level 0 visible
        cur_visible_mask = (
            (self.nearest_voxel_levels == 0) & self_lod_pixel_mask & in_frustum_mask
        )
        # tensor_debug_print("cur_visible_mask", cur_visible_mask)

        # Iterate from level 0 up to max_voxel_level (or while there are children)
        for level in range(0, max_voxel_level + 1):
            # Among these, which have visible children?
            cur_visible_and_has_visible_children_mask = (
                cur_visible_mask & has_children_mask & child_lod_pixel_mask
            )
            # tensor_debug_print("cur_visible_and_has_visible_children_mask", cur_visible_and_has_visible_children_mask)

            # Voxels that are visible and either have no children or their children are not visible
            cur_visible_has_no_visible_children_mask = cur_visible_mask & (
                ~cur_visible_and_has_visible_children_mask
            )
            # tensor_debug_print("cur_visible_has_no_visible_children_mask", cur_visible_has_no_visible_children_mask)

            # Mark these voxels as visible
            self.lod_visible = (
                self.lod_visible | cur_visible_has_no_visible_children_mask
            )
            # tensor_debug_print("self.lod_visible", self.lod_visible)

            if not cur_visible_and_has_visible_children_mask.any():
                # If no children found, break early
                break

            # children_hashes is (N,8); extract rows for cur_visible_children
            visible_children_hashes = self.children_hashes[
                cur_visible_and_has_visible_children_mask
            ]  # (M,8)
            # tensor_debug_print("visible_children_hashes", visible_children_hashes)

            # Remove -1 entries:
            valid_visible_children_hashes = visible_children_hashes[
                visible_children_hashes != -1
            ]
            # tensor_debug_print("valid_visible_children_hashes", valid_visible_children_hashes)

            if not valid_visible_children_hashes.numel() > 0:
                break
            valid_visible_children_order = torch.searchsorted(
                self.combined_hash, valid_visible_children_hashes
            )

            # Prepare cur_level_mask for next iteration: use valid children indices
            cur_visible_mask = torch.zeros_like(cur_visible_mask, dtype=torch.bool)
            cur_visible_mask[valid_visible_children_order] = True

        # logging.debug(f"self.lod_visible true, {self.lod_visible.sum().item()}")

        # logging.debug(f"----- update_lod_visible complete ----------")

    def update_lod_visible_counter(self):
        self.lod_visible_counter += self.lod_visible.to(dtype=torch.long)


def get_gaussian_array(gaussians: VoxelGaussianArray, sorted_order):
    return VoxelGaussianArray.from_tensors(
        combined_hash=gaussians.combined_hash[sorted_order],
        root_voxel_hash=gaussians.root_voxel_hash[sorted_order],
        relative_position_index_hash=gaussians.relative_position_index_hash[
            sorted_order
        ],
        nearest_voxel_levels=gaussians.nearest_voxel_levels[sorted_order],
        voxel_based_translations=gaussians.voxel_based_translations[sorted_order],
        voxel_based_scales=gaussians.voxel_based_scales[sorted_order],
        color=gaussians.color[sorted_order],
        opacity=gaussians.opacity[sorted_order],
        parent_hashes=gaussians.parent_hashes[sorted_order],
        children_hashes=gaussians.children_hashes[sorted_order],
        lod_pixel=gaussians.lod_pixel[sorted_order],
        lod_visible=gaussians.lod_visible[sorted_order],
        lod_visible_counter=gaussians.lod_visible_counter[sorted_order],
    )


def cat_gaussian_array(
    gaussians_0: VoxelGaussianArray, gaussians_1: VoxelGaussianArray
):
    return VoxelGaussianArray.from_tensors(
        combined_hash=torch.cat(
            [gaussians_0.combined_hash, gaussians_1.combined_hash], dim=0
        ),
        root_voxel_hash=torch.cat(
            [gaussians_0.root_voxel_hash, gaussians_1.root_voxel_hash], dim=0
        ),
        relative_position_index_hash=torch.cat(
            [
                gaussians_0.relative_position_index_hash,
                gaussians_1.relative_position_index_hash,
            ],
            dim=0,
        ),
        nearest_voxel_levels=torch.cat(
            [gaussians_0.nearest_voxel_levels, gaussians_1.nearest_voxel_levels], dim=0
        ),
        voxel_based_translations=torch.cat(
            [
                gaussians_0.voxel_based_translations,
                gaussians_1.voxel_based_translations,
            ],
            dim=0,
        ),
        voxel_based_scales=torch.cat(
            [gaussians_0.voxel_based_scales, gaussians_1.voxel_based_scales], dim=0
        ),
        color=torch.cat([gaussians_0.color, gaussians_1.color], dim=0),
        opacity=torch.cat([gaussians_0.opacity, gaussians_1.opacity], dim=0),
        parent_hashes=torch.cat(
            [gaussians_0.parent_hashes, gaussians_1.parent_hashes], dim=0
        ),
        children_hashes=torch.cat(
            [gaussians_0.children_hashes, gaussians_1.children_hashes], dim=0
        ),
        lod_pixel=torch.cat([gaussians_0.lod_pixel, gaussians_1.lod_pixel], dim=0),
        lod_visible=torch.cat(
            [gaussians_0.lod_visible, gaussians_1.lod_visible], dim=0
        ),
        lod_visible_counter=torch.cat(
            [gaussians_0.lod_visible_counter, gaussians_1.lod_visible_counter], dim=0
        ),
    )


class GaussianModel:
    def setup_functions(self):
        """
        定义和初始化一些用于处理3D高斯模型参数的函数。
        """

        # 定义构建3D高斯协方差矩阵的函数
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            """
            scaling here is 3d
            """
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            # 计算实际的协方差矩阵
            actual_covariance = L @ L.transpose(1, 2)
            # 提取对称部分
            symm = strip_symmetric(actual_covariance)
            return symm

        # 初始化一些激活函数
        # 用exp函数确保尺度参数非负
        self.scaling_activation = torch.exp
        # 尺度参数的逆激活函数，用于梯度回传
        self.scaling_inverse_activation = torch.log

        # 协方差矩阵的激活函数
        self.covariance_activation = build_covariance_from_scaling_rotation

        # 用sigmoid函数确保不透明度在0到1之间
        self.opacity_activation = torch.sigmoid
        # 不透明度的逆激活函数
        self.inverse_opacity_activation = inverse_sigmoid

        # 用于标准化旋转参数的函数
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree, input_max_voxel_length, input_max_voxel_level: int):
        """
        初始化3D高斯模型的参数。

        :param sh_degree: 球谐函数的最大次数，用于控制颜色表示的复杂度。
        :param input_max_voxel_length: the max voxel length
        :param input_max_voxel_level: the max level of the voxel
        """

        print("Start to init the gaussian model")

        # 当前激活的球谐次数，初始为0
        self.active_sh_degree = 0
        # 允许的最大球谐次数
        self.max_sh_degree = sh_degree

        # Set up the voxel related property.
        self.max_voxel_length = input_max_voxel_length
        self.max_voxel_level = input_max_voxel_level

        # To store voxel based gaussian information.
        self.voxel_gaussian_array = VoxelGaussianArray()

        # 3D高斯的中心位置（均值）
        self._xyz = torch.empty(0)

        # 第一个球谐系数，用于表示基础颜色
        self._features_dc = torch.empty(0)
        # 其余的球谐系数，用于表示颜色的细节和变化
        self._features_rest = torch.empty(0)

        # 3D高斯的尺度参数，控制高斯的宽度
        self._scaling = torch.empty(0)

        # 3D高斯的旋转参数，用四元数表示
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)

        # ??? Trick?
        # 在2D投影中，每个高斯的最大半径
        self.max_radii2D = torch.empty(0)

        # 用于累积3D高斯中心位置的梯度
        self.xyz_gradient_accum = torch.empty(0)

        # ??? Refer to the viewpoint and add_densification_stats
        self.denom = torch.empty(0)

        # 优化器，用于调整上述参数以改进模型
        self.optimizer = None

        # 设置在训练过程中，用于密集化处理的3D高斯点的比例
        self.percent_dense = 0

        # ??? learning rate? where?
        self.spatial_lr_scale = 0

        # 调用setup_functions来初始化一些处理函数

        self.setup_functions()

        self.debug_output_path = "/tmp/"

        print("Finish init the gaussian model")

    def capture(self):
        return (
            self.active_sh_degree,
            # Capture the voxel related property.
            self.max_voxel_length,
            self.max_voxel_level,
            self.voxel_level,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args):
        (
            self.active_sh_degree,
            # Load the voxel related property.
            self.max_voxel_length,
            self.max_voxel_level,
            self.voxel_level,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            xyz_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale,
        ) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_visible_scaling(self):
        return self.get_scaling[self.voxel_gaussian_array.lod_visible]

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_visible_rotation(self):
        return self.get_rotation[self.voxel_gaussian_array.lod_visible]

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_visible_xyz(self):
        return self.get_xyz[self.voxel_gaussian_array.lod_visible]

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_visible_features(self):
        return self.get_features[self.voxel_gaussian_array.lod_visible]

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_visible_features_dc(self):
        return self.get_features_dc[self.voxel_gaussian_array.lod_visible]

    @property
    def get_features_rest(self):
        return self._features_rest

    @property
    def get_visible_features_rest(self):
        return self.get_features_rest[self.voxel_gaussian_array.lod_visible]

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_visible_opacity(self):
        return self.get_opacity[self.voxel_gaussian_array.lod_visible]

    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        return self._exposure[self.exposure_mapping[image_name]]

    # ??? This is a tensor?
    # Get voxel_level
    @property
    def get_voxel_level(self):
        return self.voxel_level

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling.repeat(1, 3), scaling_modifier, self._rotation
        )

    def get_visible_covariance(self, scaling_modifier=1):
        return self.get_covariance(scaling_modifier)[
            self.voxel_gaussian_array.lod_visible
        ]

    def get_voxel_length(self, query_level):
        """
        Calculate the voxel length for the given query level.
        """
        # Ensure the query level is a tensor for batch operations
        query_level = torch.clamp(query_level, 0, self.max_voxel_level)
        voxel_length = self.max_voxel_length / (2**query_level)
        return voxel_length

    def get_voxel_sphere_radius(self, query_level):
        """
        Calculate the sphere radius at the voxel for the given query level.
        """
        return 0.6 * self.get_voxel_length(query_level)

    def get_nearest_voxel_level(self, length, without_clamp=False):
        """
        Find the smallest voxel level where the corresponding voxel length is greater than or equal to the given length.
        """
        length = length.squeeze()
        if length.ndim == 0:
            length = length.unsqueeze(0)
        assert torch.all(length >= 0), f"Assert failed, length:{length}"

        length = torch.clamp(length, max=self.max_voxel_length)

        ratio = self.max_voxel_length / length
        voxel_level = torch.round(torch.log2(ratio))

        if without_clamp:
            return voxel_level.long()
        else:
            return torch.clamp(voxel_level.long(), 0, self.max_voxel_level)

    def get_nearest_voxel_index(self, level, query_translation):

        # Get the voxel length for each level and reshape for broadcasting with the 3D coordinates
        voxel_length = self.get_voxel_length(level)  # Shape: (N,)
        voxel_length = voxel_length[:, None]  # Reshape to (N, 1) for broadcasting

        nearest_index = torch.floor(query_translation / voxel_length).long()

        return nearest_index

    def get_root_voxel_index(self, query_translation):
        nearest_index = torch.floor(query_translation / self.max_voxel_length).long()
        return nearest_index

    def get_nearest_voxel_center(self, level, query_translation):
        """
        Calculate the nearest voxel center based on the provided voxel level and query translation.

        Parameters:
        - level (torch.Tensor): A 1D tensor representing the voxel levels for each query.
        - query_translation (torch.Tensor): A 2D tensor representing the query translation (e.g., xyz coordinates).

        Returns:
        - torch.Tensor: A 2D tensor representing the coordinates of the nearest voxel center.
        """
        # logging.debug("-----get_nearest_voxel_center start-----")
        # tensor_debug_print("level", level)
        # tensor_debug_print("query_translation", query_translation)
        # Get the voxel length for each level and reshape for broadcasting with the 3D coordinates
        voxel_length = self.get_voxel_length(level)  # Shape: (N,)
        voxel_length = voxel_length[:, None]  # Reshape to (N, 1) for broadcasting
        # tensor_debug_print("voxel_length", voxel_length)

        # Perform element-wise division and floor to get the nearest center, then scale back
        nearest_center = (
            torch.floor(query_translation / voxel_length) * voxel_length
            + voxel_length / 2
        )

        # logging.debug("-----get_nearest_voxel_center end-----")

        return nearest_center

    def get_relative_position_translation(
        self, relative_position_index_hash: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the relative translation offsets from the relative position index hash in a fully vectorized manner.

        Args:
            relative_position_index_hash (torch.Tensor): Tensor of shape (N,) containing the relative position index hash.

        Returns:
            torch.Tensor: Tensor of shape (N, 3) containing the accumulated relative translation.
        """
        device = relative_position_index_hash.device
        N = relative_position_index_hash.size(0)

        # Relative position translation mapping (8 possible child positions)
        translation_offsets = torch.tensor(
            [
                [0, 0, 0],
                [-0.5, -0.5, -0.5],  # 1
                [-0.5, -0.5, 0.5],  # 2
                [-0.5, 0.5, -0.5],  # 3
                [-0.5, 0.5, 0.5],  # 4
                [0.5, -0.5, -0.5],  # 5
                [0.5, -0.5, 0.5],  # 6
                [0.5, 0.5, -0.5],  # 7
                [0.5, 0.5, 0.5],  # 8
            ],
            device=device,
        )  # Shape: (8, 3)

        # Generate powers of 10 for extracting digits efficiently (from 10^(level-1) to 10^0)
        power_tens = torch.pow(
            10, torch.arange(8, -1, -1, device=device)
        ).long()  # Shape: (max_levels,)
        tensor_debug_print("power_tens", power_tens)

        # Expand dimensions for broadcasting: (max_levels, N)
        power_tens_expanded = power_tens.view(-1, 1)  # Shape: (max_levels, 1)
        tensor_debug_print("power_tens_expanded", power_tens_expanded)

        # Extract the digits from relative_position_index_hash for each level in a single operation
        relative_indices = (
            torch.div(
                relative_position_index_hash.unsqueeze(0),
                power_tens_expanded,
                rounding_mode="trunc",
            )
            % 10
        )
        tensor_debug_print("relative_indices", relative_indices)

        # Get translation offsets for valid indices (masked where invalid)
        valid_offsets = translation_offsets[relative_indices]
        tensor_debug_print("valid_offsets", valid_offsets)

        # Compute scaling factor for each level (1 / (2^level))
        scaling_factors = (
            self.max_voxel_length
            * 1
            / (2 ** torch.arange(1, 10, 1, device=device)).view(-1, 1, 1)
        )  # Shape: (max_levels, 1, 1)
        tensor_debug_print("scaling_factors", scaling_factors)

        # Compute weighted translation offsets and sum across levels
        relative_translation = (valid_offsets * scaling_factors).sum(
            dim=0
        )  # Shape: (N, 3)
        tensor_debug_print("relative_translation", relative_translation)

        return relative_translation

    def get_voxel_center(self, combined_hashes):
        """
        Computes the voxel center coordinates based on combined voxel hashes.

        Args:
            combined_hashes (torch.Tensor): A tensor of shape (N,) containing combined voxel hashes.

        Returns:
            torch.Tensor: A tensor of shape (N, 3) containing the voxel center coordinates.
        """
        # Extract root voxel hash and relative position index hash
        (
            root_voxel_hash,
            relative_position_index_hash,
        ) = self.get_root_voxel_hash_and_relative_position_index_hash(combined_hashes)

        # Convert root voxel hash to root voxel index
        root_voxel_index = self.get_hash_as_voxel_index(root_voxel_hash)

        root_voxel_center = (
            root_voxel_index * self.max_voxel_length + self.max_voxel_length / 2
        )

        # Compute relative translation based on relative position index hash
        relative_translation = self.get_relative_position_translation(
            relative_position_index_hash
        )

        # Compute final voxel center by adding relative translation to root center
        voxel_center = root_voxel_center + relative_translation

        return voxel_center

    def get_relative_position_index_hash(
        self, query_level: torch.Tensor, query_translation: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes a unique hash based on relative positions across multiple voxel levels.

        Each Gaussian's relative position index is calculated for all applicable levels (from 1 to num_levels).
        The final hash is a weighted sum of these relative indices, ensuring uniqueness.
        For root voxels (level 0), the hash is set to 0.

        Args:
            query_level (torch.Tensor): Tensor of shape (N,) containing the voxel levels.
            query_translation (torch.Tensor): Tensor of shape (N, 3) containing translation vectors.

        Returns:
            torch.Tensor: Tensor of shape (N,) containing the relative position index hash for each translation.
        """
        device = query_level.device

        # Define number of levels
        num_levels = self.max_voxel_level  # e.g., 9
        N = query_translation.size(0)  # Number of queries

        # Create a levels tensor (1 to num_levels) and broadcast it
        levels = torch.arange(1, num_levels + 1, device=device).view(
            -1, 1
        )  # Shape: (num_levels, 1)
        levels_broadcast = levels.repeat(1, N)  # Shape: (num_levels, N)

        # print(f"The size of levels_broadcast is {levels_broadcast.size()}")  # Should print torch.Size([num_levels, N])

        # Broadcast query_level for comparison
        query_level_broadcast = query_level.view(1, -1).repeat(
            num_levels, 1
        )  # Shape: (num_levels, N)

        # Create a mask where query_level >= current level
        cur_voxel_mask = (
            query_level_broadcast >= levels_broadcast
        )  # Shape: (num_levels, N)

        # Compute upper levels
        upper_levels_broadcast = levels_broadcast - 1  # Shape: (num_levels, N)

        # Expand query_translation for batch processing
        query_translation_expanded = query_translation.view(1, N, 3).repeat(
            num_levels, 1, 1
        )  # Shape: (num_levels, N, 3)
        # print(f"The size of query_translation_expanded is {query_translation_expanded.size()}")  # Should print torch.Size([num_levels, N, 3])

        # Flatten the batched tensors
        upper_levels_flattened = upper_levels_broadcast.view(
            -1
        )  # Shape: (num_levels * N,)
        query_translation_flattened = query_translation_expanded.view(
            -1, 3
        )  # Shape: (num_levels * N, 3)

        # Compute voxel_based_translation_upper using the flattened tensors
        voxel_based_translation_upper_flattened = self.get_nearest_voxel_center(
            upper_levels_flattened, query_translation_flattened
        )  # Shape: (num_levels * N, 3)

        # print(f"the voxel_based_translation_upper_flattened is {voxel_based_translation_upper_flattened}")

        # Reshape back to (num_levels, N, 3)
        voxel_based_translation_upper = voxel_based_translation_upper_flattened.view(
            num_levels, N, 3
        )

        # Compute local coordinates within the upper voxel
        local_coords = (
            query_translation_flattened.view(num_levels, N, 3)
            - voxel_based_translation_upper
        )  # Shape: (num_levels, N, 3)

        # Determine bits based on local_coords
        bit_x = (local_coords[:, :, 0] >= 0).long()  # Shape: (num_levels, N)
        bit_y = (local_coords[:, :, 1] >= 0).long()  # Shape: (num_levels, N)
        bit_z = (local_coords[:, :, 2] >= 0).long()  # Shape: (num_levels, N)

        # Combine bits to form relative_index (1 to 8)
        relative_index = (
            (bit_x << 2) | (bit_y << 1) | bit_z
        ) + 1  # Shape: (num_levels, N)

        # Compute weights for each level using exponential weighting: 10^(9 - level)
        weights = torch.pow(10, (9 - levels)).long()  # Shape: (num_levels, 1)

        # Compute weighted_relative_index
        weighted_relative_index = relative_index * weights  # Shape: (num_levels, N)

        # print(f"the cur_voxel_mask is {cur_voxel_mask}")
        # print(f"the relative_index is {relative_index}")
        # print(f"the weights is {weights}")
        # print(f"the weighted_relative_index is {weighted_relative_index}")

        # Apply mask to consider only valid levels
        weighted_relative_index = (
            weighted_relative_index * cur_voxel_mask.long()
        )  # Shape: (num_levels, N)

        # Accumulate the weighted relative indices into the hash
        relative_index_hash = weighted_relative_index.sum(dim=0)  # Shape: (N,)

        return relative_index_hash

    def get_duplicate_voxel_mask(self):
        _, combined_hash_inverse_indices = torch.unique(
            self.voxel_gaussian_array.combined_hash, dim=0, return_inverse=True
        )

        combined_hash_occurrences = torch.bincount(combined_hash_inverse_indices)

        # TODO(yu zhang): We shold not see duplicate voxel any more?
        combined_hash_duplicate_voxel_mask = (
            combined_hash_occurrences[combined_hash_inverse_indices] > 1
        )
        # logging.debug(f"combined_hash_duplicate_voxel_mask.true: {combined_hash_duplicate_voxel_mask.sum()}")

        exp_scaling = torch.exp(self._scaling)
        exp_scaling = exp_scaling.squeeze(1)

        nearest_voxel_levels_with_clamp = self.get_nearest_voxel_level(
            2 * exp_scaling, without_clamp=False
        )
        nearest_voxel_index = self.get_nearest_voxel_index(
            nearest_voxel_levels_with_clamp, self._xyz
        )

        combined_voxel_data = torch.cat(
            [nearest_voxel_levels_with_clamp.unsqueeze(1), nearest_voxel_index], dim=1
        )

        unique_voxels, inverse_indices = torch.unique(
            combined_voxel_data, dim=0, return_inverse=True
        )

        occurrences = torch.bincount(inverse_indices)
        duplicate_voxel_mask = occurrences[inverse_indices] > 1

        # logging.debug(f"duplicate_voxel_mask.true: {duplicate_voxel_mask.sum()}")
        # tensor_distribution_debug_print("occurrences", occurrences)

        # Print up to 5 duplicate voxel groups by their combined_hash values
        duplicate_voxel_ids = torch.nonzero(occurrences > 1, as_tuple=False).flatten()
        num_examples = min(5, duplicate_voxel_ids.numel())

        if num_examples > 0:
            # logging.debug("Showing up to 5 duplicate voxel groups (combined_hash values):")
            for voxel_id in duplicate_voxel_ids[:num_examples]:
                voxel_value = unique_voxels[voxel_id]
                matching_indices = torch.nonzero(inverse_indices == voxel_id).squeeze()
                if matching_indices.ndim == 0:
                    matching_indices = matching_indices.unsqueeze(0)

                matching_hashes = self.voxel_gaussian_array.combined_hash[
                    matching_indices
                ]
                # logging.debug(f"Voxel: {voxel_value.tolist()} -> combined_hashes: {matching_hashes.tolist()}")
        # else:
        # logging.debug("No duplicate voxel groups found.")
        return duplicate_voxel_mask

    def get_relative_position_index_parent_level(
        self, relative_index_position_hash: torch.Tensor, parent_level: torch.Tensor
    ) -> torch.Tensor:
        """
        Extracts the relative position index for each Gaussian at the specified query_level from the combined hash.

        Args:
            relative_index_position_hash (torch.Tensor): Tensor of shape (N,) containing the combined hash.
            query_level (torch.Tensor): Tensor of shape (N,) containing the voxel levels.

        Returns:
            torch.Tensor: Tensor of shape (N,) containing the relative position index (0-9) for each Gaussian at the query_level.
        """
        # Ensure query_level is within the expected range (1 to 9)
        # If not, clamp to the valid range or handle accordingly
        # Here, we assume query_level is between 1 and 9 inclusive
        assert torch.all(
            (parent_level >= 0) & (parent_level <= 9)
        ), "query_level must be between 1 and 9 inclusive."

        device = relative_index_position_hash.device
        N = relative_index_position_hash.size(0)

        # Define powers of ten from 10^8 to 10^0 for levels 1 to 9
        power_tens = torch.tensor(
            [
                10**8,
                10**7,
                10**6,
                10**5,
                10**4,
                10**3,
                10**2,
                10**1,
                10**0,
            ],
            device=device,
            dtype=torch.long,
        )  # Shape: (9,)

        # Adjust query_level to zero-based index for indexing into power_tens
        query_level_indices = parent_level

        # Gather the corresponding power of ten for each Gaussian based on its query_level
        divisor = power_tens[query_level_indices]  # Shape: (N,)

        # Perform integer division and modulo to extract the relative index
        relative_index = (
            torch.div(relative_index_position_hash, divisor, rounding_mode="trunc") % 10
        )  # Shape: (N,)
        return relative_index

    def generate_children_relative_position_index(
        self,
        relative_index_position_hash: torch.Tensor,
        nearest_voxel_level: torch.Tensor,
    ) -> torch.Tensor:
        """
        Given a batch of parents' relative position index hashes and their corresponding voxel levels, generate the
        8 child hashes for each parent. Children are formed by setting the digit at
        (nearest_voxel_level) to each value 1..8, leaving higher-level digits intact
        and the rest as zeros.

        Returns:
            torch.Tensor: Shape (N,8). For each parent, 8 child hashes are generated
                        corresponding to the next level with child index 1..8.
        """

        device = relative_index_position_hash.device

        # Powers of 10 for levels 1..9, aligned so index=0 => level=1 => 10^8
        powers_of_ten = torch.tensor(
            [
                10**8,
                10**7,
                10**6,
                10**5,
                10**4,
                10**3,
                10**2,
                10**1,
                10**0,
            ],
            device=device,
            dtype=torch.long,
        )  # shape: (9,)

        child_divisor = powers_of_ten[nearest_voxel_level]  # shape: (N,)

        # To ensure we wipe out any digits below 'child_level' in parent_hash:
        #   base = parent_hash - (parent_hash % child_divisor)
        # This sets all lower-level digits to 0, preserving only the higher-level digits.
        base = relative_index_position_hash - (
            relative_index_position_hash % child_divisor
        )

        # We'll add each child digit (1..8) at that next level position
        # Make an array [1,2,...,8], shape (8,):
        child_digits = torch.arange(1, 9, device=device, dtype=torch.long)

        # For each parent in base (shape (N,)), compute 8 children => shape (N,8)
        # children = base[:,None] + child_digits[None,:]* child_divisor[:,None]
        children_hash = base.unsqueeze(1) + child_digits.unsqueeze(
            0
        ) * child_divisor.unsqueeze(1)

        return children_hash

    def get_parent_relative_index_hash(
        self, relative_index_position_hash: torch.Tensor, parent_level: torch.Tensor
    ) -> torch.Tensor:
        """
        Extracts the parent's relative index hash for each Gaussian at the specified parent_level
        by truncating digits below the parent level.

        Args:
            relative_index_position_hash (torch.Tensor): Tensor of shape (N,) containing the combined hash.
            parent_level (torch.Tensor): Tensor of shape (N,) containing the voxel levels.

        Returns:
            torch.Tensor: Tensor of shape (N,) containing the parent's relative index hash.
        """
        # Ensure parent_level is within the expected range (0 to 8)
        assert torch.all(
            (parent_level >= 0) & (parent_level <= 9)
        ), "parent_level must be between 0 and 8 inclusive."

        device = relative_index_position_hash.device

        # Define powers of ten from 10^8 to 10^0
        power_tens = torch.tensor(
            [
                10**9,
                10**8,
                10**7,
                10**6,
                10**5,
                10**4,
                10**3,
                10**2,
                10**1,
            ],
            device=device,
            dtype=torch.long,
        )  # Shape: (9,)

        # Gather the corresponding power of ten for each Gaussian based on its parent_level
        divisor = power_tens[parent_level]  # Shape: (N,)

        # Remove all digits below the parent level by truncation
        parent_relative_index_hash = (
            torch.div(relative_index_position_hash, divisor, rounding_mode="trunc")
            * divisor
        )

        return parent_relative_index_hash

    def get_voxel_index_as_hash(self, voxel_index):
        # TODO(yu zhang): 2*10 may not be enough for large data set.
        # Adjusted base to avoid overflow in int32 format
        base = torch.tensor(
            [2**20, 2**10, 1], device=voxel_index.device, dtype=torch.long
        )

        # Multiply and sum along the last dimension to generate unique hash values
        adjusted_voxel_index = voxel_index + 2**9
        hash_values = (adjusted_voxel_index * base).sum(dim=-1)
        return hash_values

    def get_hash_as_voxel_index(self, voxel_hash):
        """
        Converts a voxel hash back to its corresponding voxel index in a GPU-efficient way.

        Args:
            voxel_hash (torch.Tensor): A tensor of shape (N,) containing voxel hashes.

        Returns:
            torch.Tensor: A tensor of shape (N, 3) containing the voxel indices.
        """
        # Define the base values for decoding (same as in get_voxel_index_as_hash)
        base = torch.tensor(
            [2**20, 2**10, 1], device=voxel_hash.device, dtype=torch.long
        )

        # Compute voxel indices efficiently using broadcasting
        voxel_index = torch.div(
            voxel_hash.unsqueeze(-1), base, rounding_mode="trunc"
        )  # Shape: (N, 3)
        voxel_index = voxel_index % torch.tensor(
            [2**10, 2**10, 2**10], device=voxel_hash.device, dtype=torch.long
        )

        # Reverse the offset applied in get_voxel_index_as_hash
        voxel_index -= 2**9

        return voxel_index

    def get_combined_hash(self, root_voxel_hashes, relative_position_index_hash):
        return root_voxel_hashes * 10**9 + relative_position_index_hash

    def get_root_voxel_hash_and_relative_position_index_hash(self, combined_hash):
        # Extract root voxel hash using torch.div with rounding_mode='floor'
        root_voxel_hash = torch.div(combined_hash, 10**9, rounding_mode="floor")

        # Extract relative position index hash by modulo operation
        relative_position_index_hash = combined_hash % 10**9

        return root_voxel_hash, relative_position_index_hash

    def get_root_gaussian_orders_by_root_voxel_hashes(self, query_root_voxel_hashes):
        # Perform binary search to find insertion indices
        query_hash_orders = torch.searchsorted(
            self.root_voxel_hashes, query_root_voxel_hashes
        )

        # Initialize orders with -1 indicating "not found"
        query_gaussian_orders = -torch.ones_like(
            query_root_voxel_hashes, dtype=torch.long, device="cuda"
        )

        # Create a mask for valid indices where the hash matches
        valid_mask = (query_hash_orders < self.root_voxel_hashes.size(0)) & (
            self.root_voxel_hashes[query_hash_orders] == query_root_voxel_hashes
        )

        # Assign the found indices to the result tensor
        query_gaussian_orders[valid_mask] = query_hash_orders[valid_mask]

        return query_gaussian_orders

    def get_root_gaussian_ids_by_root_voxel_hashes(self, query_root_voxel_hashes):
        # Retrieve the orders (indices) corresponding to the query hashes
        query_orders = self.get_root_gaussian_orders_by_root_voxel_hashes(
            query_root_voxel_hashes
        )

        # Initialize Gaussian IDs with -1 indicating "not found"
        query_gaussian_ids = -torch.ones_like(
            query_root_voxel_hashes, dtype=torch.long, device="cuda"
        )

        # Create a mask for valid orders (where the index is not -1)
        valid_mask = query_orders != -1

        # Assign the Gaussian IDs where the mask is True
        query_gaussian_ids[valid_mask] = self.root_gaussian_ids[
            query_orders[valid_mask]
        ]

        return query_gaussian_ids

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def compute_counts(self, unique_indices, total_elements):
        """
        Computes the counts of each unique key based on their indices.

        Args:
            unique_indices (torch.Tensor): 1D tensor containing indices of unique keys.
            total_elements (int): Total number of elements in the sorted tensor.

        Returns:
            torch.Tensor: 1D tensor containing counts of each unique key.
        """
        if unique_indices.numel() == 0:
            return torch.tensor([], device=unique_indices.device)

        # Compute the differences between consecutive unique indices
        counts = unique_indices[1:] - unique_indices[:-1]

        # Handle the last unique key
        last_count = total_elements - unique_indices[-1]
        counts = torch.cat([counts, last_count.unsqueeze(0)])

        return counts

    def create_unsorted_voxel_gaussian_array(
        self, raw_lengths, raw_translations, raw_opacities
    ):
        logging.debug("----------create_unsorted_voxel_gaussian_array start----------")
        array = VoxelGaussianArray()
        array.nearest_voxel_levels = self.get_nearest_voxel_level(raw_lengths)

        # scales are loged
        array.voxel_based_scales = (
            torch.tensor(
                [
                    self.get_voxel_sphere_radius(level)
                    for level in array.nearest_voxel_levels
                ]
            )
            .unsqueeze(1)
            .cuda()
        )
        # tensor_debug_print("array.voxel_based_scales", array.voxel_based_scales, True)

        array.voxel_based_translations = self.get_nearest_voxel_center(
            array.nearest_voxel_levels, raw_translations
        )

        array.relative_position_index_hash = self.get_relative_position_index_hash(
            array.nearest_voxel_levels, raw_translations
        )
        array.root_voxel_hash = self.get_voxel_index_as_hash(
            self.get_root_voxel_index(raw_translations)
        )

        array.combined_hash = self.get_combined_hash(
            array.root_voxel_hash, array.relative_position_index_hash
        )

        assert (
            array.root_voxel_hash.shape
            == array.nearest_voxel_levels.shape
            == array.relative_position_index_hash.shape
        ), f"Shapes mismatch: root_voxel_hash {array.root_voxel_hash.shape}, nearest_voxel_levels {array.nearest_voxel_levels.shape}, relative_position_index {array.relative_position_index.shape}"

        num_gaussians = array.combined_hash.size(0)

        array.color = torch.full((num_gaussians, 3), 0, dtype=torch.long, device="cuda")
        array.opacity = raw_opacities
        array.parent_hashes = torch.full(
            (num_gaussians,), -1, dtype=torch.long, device="cuda"
        )

        array.children_hashes = torch.full(
            (num_gaussians, 8), -1, dtype=torch.long, device="cuda"
        )

        array.lod_pixel = torch.full(
            (num_gaussians,), 0, dtype=torch.float32, device="cuda"
        )
        array.lod_visible = torch.full(
            (num_gaussians,), False, dtype=torch.bool, device="cuda"
        )
        array.lod_visible_counter = torch.full(
            (num_gaussians,), 0, dtype=torch.long, device="cuda"
        )

        return array

    def create_unsorted_voxel_gaussian_array_children_only(self, selected_pts_mask):
        num_parents = selected_pts_mask.sum()
        num_children_per_parent = 4
        num_gaussians = num_parents * num_children_per_parent

        array = VoxelGaussianArray()

        # ----- select parent attributes -----
        parent_nearest_voxel_levels = self.voxel_gaussian_array.nearest_voxel_levels[
            selected_pts_mask
        ]
        parent_relative_position_index_hash = (
            self.voxel_gaussian_array.relative_position_index_hash[selected_pts_mask]
        )
        parent_root_voxel_hash = self.voxel_gaussian_array.root_voxel_hash[
            selected_pts_mask
        ]
        parent_combined_hash = self.voxel_gaussian_array.combined_hash[
            selected_pts_mask
        ]
        parent_voxel_scales = self.voxel_gaussian_array.voxel_based_scales[
            selected_pts_mask
        ]

        # ----- expand attributes for children (repeat per chosen K) -----
        array.nearest_voxel_levels = (
            parent_nearest_voxel_levels.repeat_interleave(num_children_per_parent) + 1
        )
        array.voxel_based_scales = (
            (parent_voxel_scales / 2)
            .repeat_interleave(num_children_per_parent)
            .unsqueeze(1)  # -> [num_gaussians, 1]
        )
        array.root_voxel_hash = parent_root_voxel_hash.repeat_interleave(
            num_children_per_parent
        )
        array.color = self.voxel_gaussian_array.color[
            selected_pts_mask
        ].repeat_interleave(num_children_per_parent, dim=0)
        array.opacity = self.voxel_gaussian_array.opacity[
            selected_pts_mask
        ].repeat_interleave(num_children_per_parent, dim=0)
        array.parent_hashes = parent_combined_hash.repeat_interleave(
            num_children_per_parent
        )

        # ----- generate 8 children per parent, then select K and flatten -----
        child_idx_all = self.generate_children_relative_position_index(
            parent_relative_position_index_hash, parent_nearest_voxel_levels
        )
        # Ensure shape [num_parents, 8]
        if child_idx_all.dim() == 1:
            child_idx_all = child_idx_all.view(num_parents, -1)
        else:
            child_idx_all = child_idx_all.view(num_parents, 8)

        assert (
            child_idx_all.size(0) == num_parents
            and child_idx_all.size(1) >= num_children_per_parent
        ), f"child_idx_all has shape {tuple(child_idx_all.shape)}, expected ({num_parents}, >= {num_children_per_parent})"

        # Strategy: pick the first K children per parent (or customize a selection policy here)
        # indices you want in raw code space
        selected_raw = [0, 3, 5, 6]

        # apply that selection along axis=1
        child_idx = child_idx_all[:, selected_raw]  # shape [num_parents, 4]

        children_relative_position_index_hash = child_idx.reshape(-1)

        array.relative_position_index_hash = children_relative_position_index_hash
        array.combined_hash = self.get_combined_hash(
            array.root_voxel_hash, array.relative_position_index_hash
        )

        # ----- children’s own children (next level) placeholder -----
        array.children_hashes = torch.full(
            (num_gaussians, 8), -1, dtype=torch.long, device="cuda"
        )

        # ----- LoD attributes -----
        array.lod_pixel = torch.zeros(
            (num_gaussians,), dtype=torch.float32, device="cuda"
        )
        array.lod_visible = torch.zeros(
            (num_gaussians,), dtype=torch.bool, device="cuda"
        )
        array.lod_visible_counter = torch.full(
            (num_gaussians,), 0, dtype=torch.long, device="cuda"
        )

        # ----- translations -----
        array.voxel_based_translations = self.get_voxel_center(array.combined_hash)

        # Final sanity check
        assert (
            array.relative_position_index_hash.numel() == num_gaussians
        ), f"children idx len {array.relative_position_index_hash.numel()} != num_gaussians {num_gaussians}"

        return array

    def set_debug_output_path(self, debug_output_path):
        logging.error(f"debug_output_path: {debug_output_path}")
        self.debug_output_path = debug_output_path

        os.makedirs(debug_output_path, exist_ok=True)
        children_csv_path = os.path.join(debug_output_path, "children_histogram.csv")
        visible_csv_path = os.path.join(
            debug_output_path, "visible_counter_histogram.csv"
        )
        lod_visible_children_csv_path = os.path.join(
            debug_output_path, "lod_visible_children_histogram.csv"
        )
        lod_visible_visible_csv_path = os.path.join(
            debug_output_path, "lod_visible_visible_counter_histogram.csv"
        )

        debug_ply_path = os.path.join(debug_output_path, "debug_ply.ply")

        # Delete existing files if they exist
        for path in [
            children_csv_path,
            visible_csv_path,
            lod_visible_children_csv_path,
            lod_visible_visible_csv_path,
            debug_ply_path,
        ]:
            if os.path.exists(path):
                os.remove(path)

    def print_opacity_distribution(self):
        """
        Log histogram of visible opacities in bins [0.0,0.2), [0.2,0.4), ..., [0.8,1.0] in one line.
        """
        visible_opacity = self.get_opacity
        if visible_opacity.numel() == 0:
            logging.debug("No visible Gaussians in current batch.")
            return

        bin_edges = torch.linspace(0.0, 1.0, steps=6, device=visible_opacity.device)
        counts = torch.histc(visible_opacity, bins=len(bin_edges) - 1, min=0.0, max=1.0)
        total = counts.sum().item()

        # Collect ratios and counts separately
        ratios = [
            f"{(c.item() / total) * 100.0:5.2f}%" if total > 0 else " 0.00%"
            for c in counts
        ]
        numbers = [str(int(c.item())) for c in counts]

        # Print them in two groups plus the total
        logging.debug(
            "Opacity: r="
            + ", ".join(ratios)
            + " | c="
            + ", ".join(numbers)
            + f" | t={int(total)}"
        )

    def print_summarize_voxel_hash_counts(
        self, grouped_root_voxel_hash_counts, num_bins=10
    ):
        """
        Summarizes the counts of voxel hashes based on specified number of bins.

        Args:
            grouped_root_voxel_hash_counts (torch.Tensor):
                1D tensor on GPU containing counts of each unique voxel hash.
            num_bins (int):
                Number of bins to divide the count range into.

        Prints:
            - Number of voxel hashes in each count range.
            - Maximum count among all voxel hashes.
        """
        # Ensure the input is a 1D tensor
        assert grouped_root_voxel_hash_counts.dim() == 1, "Input tensor must be 1D."

        # Find the maximum count
        max_count = grouped_root_voxel_hash_counts.max().item()

        # Calculate bin size using ceiling to cover all counts
        bin_size = math.ceil(max_count / num_bins)

        print("Voxel Hash Counts Summary:")

        for i in range(num_bins):
            lower = i * bin_size + 1
            upper = (i + 1) * bin_size
            count = (
                (
                    (grouped_root_voxel_hash_counts >= lower)
                    & (grouped_root_voxel_hash_counts <= upper)
                )
                .sum()
                .item()
            )
            print(f"  - Voxel hashes with {lower}-{upper} elements: {count}")

        # Count voxel hashes with counts greater than the last bin
        if max_count > num_bins * bin_size:
            count_ge = (
                (grouped_root_voxel_hash_counts > num_bins * bin_size).sum().item()
            )
            print(f"  - Voxel hashes with > {num_bins * bin_size} elements: {count_ge}")

        # Print the maximum count
        print(f"  - Maximum count among all voxel hashes: {max_count}")

    def sort_gaussians(self, gaussians: VoxelGaussianArray):
        _, sorted_order = torch.sort(gaussians.combined_hash)
        sorted_gaussians = get_gaussian_array(gaussians, sorted_order)
        return sorted_gaussians

    def create_new_tensor_dict_from_voxel_gaussian_array(
        self, new_voxel_gaussian_array: VoxelGaussianArray
    ):
        num_of_gaussians = new_voxel_gaussian_array.voxel_based_translations.size(0)

        new_xyz = new_voxel_gaussian_array.voxel_based_translations

        features = (
            torch.zeros(
                (
                    new_voxel_gaussian_array.color.shape[0],
                    3,
                    (self.max_sh_degree + 1) ** 2,
                )
            )
            .float()
            .cuda()
        )
        features[:, :3, 0] = new_voxel_gaussian_array.color
        features[:, 3:, 1:] = 0.0
        new_features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        new_features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )

        opacities = self.inverse_opacity_activation(new_voxel_gaussian_array.opacity)
        new_opacities = nn.Parameter(opacities.requires_grad_(True))

        new_scaling = torch.log(new_voxel_gaussian_array.voxel_based_scales)

        new_rotation = torch.zeros((num_of_gaussians, 4), device="cuda")
        new_rotation[:, 0] = 1

        tensor_dict = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        return tensor_dict

    def cat_voxel_gaussian_array_and_tensors(
        self, new_voxel_gaussian_array: VoxelGaussianArray, new_tensor_dict
    ):
        """
        Cat the new voxel gaussian array and its related rentors in the optimizer at the same time.
        """
        self.voxel_gaussian_array = cat_gaussian_array(
            self.voxel_gaussian_array, new_voxel_gaussian_array
        )

        optimizable_tensors = self.cat_tensors_to_optimizer(new_tensor_dict)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def sort_voxel_gaussian_array_and_tensors(self):
        """
        Sort the voxel gaussian array and the related tensors in the optimizer at the same time.
        """
        _, sorted_order = torch.sort(self.voxel_gaussian_array.combined_hash)
        self.voxel_gaussian_array = get_gaussian_array(
            self.voxel_gaussian_array, sorted_order
        )

        sorted_optimizable_tensors = self.sort_tensors_in_optimizer(sorted_order)
        self._xyz = sorted_optimizable_tensors["xyz"]
        self._features_dc = sorted_optimizable_tensors["f_dc"]
        self._features_rest = sorted_optimizable_tensors["f_rest"]
        self._opacity = sorted_optimizable_tensors["opacity"]
        self._scaling = sorted_optimizable_tensors["scaling"]
        # No rotation optimized.
        # self._rotation = sorted_optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[sorted_order]
        self.denom = self.denom[sorted_order]
        self.max_radii2D = self.max_radii2D[sorted_order]

    def sort_and_deduplicate_voxels(
        self, gaussians: VoxelGaussianArray
    ) -> VoxelGaussianArray:
        """
        Sorts voxel data based on composite keys, removes duplicates, and summarizes voxel hash counts.

        Args:
            gaussians (VoxelGaussianArray): Input VoxelGaussianArray containing voxel data.

        Returns:
            VoxelGaussianArray: VoxelGaussianArray with unique entries.
        """
        gaussians.assert_is_valid()

        # Sort based on the composite key
        sorted_combined_hash, sorted_order = torch.sort(gaussians.combined_hash)

        # Apply the sorted order to all tensors
        sorted_gaussians = get_gaussian_array(gaussians, sorted_order)

        # Identify unique composite keys
        unique_mask = torch.ones_like(
            sorted_combined_hash, dtype=torch.bool, device="cuda"
        )
        unique_mask[1:] = sorted_combined_hash[1:] != sorted_combined_hash[:-1]

        # Get the indices where unique_mask is True
        unique_indices = unique_mask.nonzero(as_tuple=False).squeeze()

        if unique_indices.dim() == 0:
            unique_indices = unique_indices.unsqueeze(0)

        # Compute counts of each unique key
        total_elements = sorted_combined_hash.size(0)
        counts = self.compute_counts(unique_indices, total_elements)  # Shape: (M,)

        # Retain only unique entries
        unique_gaussians = get_gaussian_array(sorted_gaussians, unique_indices)

        # Summarize the counts
        self.print_summarize_voxel_hash_counts(counts, num_bins=30)

        return unique_gaussians

    def sort_and_deduplicate_voxels_and_tensors(self):
        """
        Sort voxel gaussians by hash, remove duplicates,
        and keep optimizer tensors and accumulators in sync.
        """
        logging.debug("sort_and_deduplicate_voxels_and_tensors started")
        gaussians = self.voxel_gaussian_array
        gaussians.assert_is_valid()

        # 1. Sort
        tensor_debug_print("gaussians.combined_hash", gaussians.combined_hash)
        sorted_hash, sorted_order = torch.sort(gaussians.combined_hash)
        self.voxel_gaussian_array = get_gaussian_array(gaussians, sorted_order)
        tensor_debug_print("sorted_hash", sorted_hash)
        tensor_debug_print("sorted_order", sorted_order)

        sorted_opt = self.sort_tensors_in_optimizer(sorted_order)
        self._xyz = sorted_opt["xyz"]
        self._features_dc = sorted_opt["f_dc"]
        self._features_rest = sorted_opt["f_rest"]
        self._opacity = sorted_opt["opacity"]
        self._scaling = sorted_opt["scaling"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[sorted_order]
        self.denom = self.denom[sorted_order]
        self.max_radii2D = self.max_radii2D[sorted_order]

        # 2. Deduplicate
        if sorted_hash.numel() == 0:
            return

        unique_mask = torch.ones_like(
            sorted_hash, dtype=torch.bool, device=sorted_hash.device
        )
        unique_mask[1:] = sorted_hash[1:] != sorted_hash[:-1]
        unique_idx = unique_mask.nonzero(as_tuple=False).squeeze(1)
        tensor_debug_print("unique_idx", unique_idx)

        if unique_idx.numel() < sorted_hash.numel():
            # Keep only unique entries
            self.voxel_gaussian_array = get_gaussian_array(
                self.voxel_gaussian_array, unique_idx
            )

            unique_opt = self.sort_tensors_in_optimizer(unique_idx)
            self._xyz = unique_opt["xyz"]
            self._features_dc = unique_opt["f_dc"]
            self._features_rest = unique_opt["f_rest"]
            self._opacity = unique_opt["opacity"]
            self._scaling = unique_opt["scaling"]

            self.xyz_gradient_accum = self.xyz_gradient_accum[unique_idx]
            self.denom = self.denom[unique_idx]
            self.max_radii2D = self.max_radii2D[unique_idx]

        # Optional: counts/summary
        counts = self.compute_counts(unique_idx, sorted_hash.size(0))
        self.print_summarize_voxel_hash_counts(counts, num_bins=30)

    def get_mask_for_gaussians_descendants(
        self,
        gaussians: VoxelGaussianArray,
        indices_to_remove: torch.Tensor,
        include_initial_indices: bool = True,
    ) -> torch.Tensor:
        """
        Deletes Gaussians with specified indices and all their descendants.

        Args:
            gaussians (VoxelGaussianArray): The input array of Gaussians.
            indices_to_remove (torch.Tensor): Tensor of indices to remove.
            include_initial_indices (bool): Whether to include the initial indices
                themselves in the removal mask. Defaults to True.

        Returns:
            torch.Tensor: Boolean mask with True for indices to remove.
        """
        # Validate input GaussianArray
        gaussians.assert_is_valid()

        # If no indices to remove, return an all-False mask
        if indices_to_remove.size(0) == 0:
            return torch.zeros(
                gaussians.combined_hash.size(0),
                dtype=torch.bool,
                device=gaussians.combined_hash.device,
            )

        # Filter valid parent hashes
        cur_parent_hashes = gaussians.parent_hashes[indices_to_remove]
        valid_parent_mask = cur_parent_hashes != -1
        valid_indices_to_remove = indices_to_remove[valid_parent_mask]
        cur_parent_hashes = cur_parent_hashes[valid_parent_mask]

        # Find parent indices in combined hash array
        cur_parent_indices = torch.searchsorted(
            gaussians.combined_hash, cur_parent_hashes
        )

        # Compute relative position index
        cur_relative_position_index = (
            self.get_relative_position_index_parent_level(
                gaussians.relative_position_index_hash[valid_indices_to_remove],
                gaussians.nearest_voxel_levels[valid_indices_to_remove] - 1,
            )
            - 1
        )
        gaussians.children_hashes[cur_parent_indices, cur_relative_position_index] = -1

        # Initialize indices-to-remove lists
        if include_initial_indices:
            all_combined_indices_to_remove = indices_to_remove.clone()
            cur_combined_indices_to_remove = indices_to_remove.clone()
        else:
            all_combined_indices_to_remove = torch.empty(
                (0,), dtype=indices_to_remove.dtype, device=indices_to_remove.device
            )
            cur_combined_indices_to_remove = indices_to_remove.clone()

        # Iterate through levels to find descendants
        for _ in range(self.max_voxel_level + 1):
            cur_children_hash_to_remove = gaussians.children_hashes[
                cur_combined_indices_to_remove
            ]

            # Flatten and filter invalid (-1)
            cur_children_hash_to_remove = cur_children_hash_to_remove[
                cur_children_hash_to_remove != -1
            ]

            if cur_children_hash_to_remove.size(0) == 0:
                break

            # Find child indices
            children_indices_to_remove = torch.searchsorted(
                gaussians.combined_hash, cur_children_hash_to_remove
            )

            # Append new indices
            all_combined_indices_to_remove = torch.cat(
                (all_combined_indices_to_remove, children_indices_to_remove)
            )

            # Continue deeper with children
            cur_combined_indices_to_remove = children_indices_to_remove

        # Build final mask
        remove_mask = torch.zeros(
            gaussians.combined_hash.size(0),
            dtype=torch.bool,
            device=gaussians.combined_hash.device,
        )
        remove_mask[all_combined_indices_to_remove] = True

        return remove_mask
    
    def get_mask_for_gaussians_ancestors(
        self,
        gaussians: VoxelGaussianArray,
        indices_to_trace: torch.Tensor,
        include_initial_indices: bool = True,
    ) -> torch.Tensor:
        """
        Traces and marks all parent Gaussians of given indices.

        Args:
            gaussians (VoxelGaussianArray): The input array of Gaussians.
            indices_to_trace (torch.Tensor): Indices whose ancestors to find.
            include_initial_indices (bool): Whether to include the initial indices themselves in the mask.

        Returns:
            torch.Tensor: Boolean mask with True for indices of all found parents (including optionally the input).
        """
        gaussians.assert_is_valid()

        if indices_to_trace.numel() == 0:
            return torch.zeros(
                gaussians.combined_hash.size(0),
                dtype=torch.bool,
                device=gaussians.combined_hash.device,
            )

        # Initialize
        if include_initial_indices:
            all_indices = indices_to_trace.clone()
            current_indices = indices_to_trace.clone()
        else:
            all_indices = torch.empty(
                (0,), dtype=indices_to_trace.dtype, device=indices_to_trace.device
            )
            current_indices = indices_to_trace.clone()

        for _ in range(self.max_voxel_level + 1):
            parent_hashes = gaussians.parent_hashes[current_indices]

            # Filter out invalid parents (-1)
            valid_mask = parent_hashes != -1
            parent_hashes = parent_hashes[valid_mask]

            if parent_hashes.numel() == 0:
                break

            parent_indices = torch.searchsorted(gaussians.combined_hash, parent_hashes)

            # Update sets
            all_indices = torch.cat((all_indices, parent_indices))
            current_indices = parent_indices

        # Final mask
        ancestor_mask = torch.zeros(
            gaussians.combined_hash.size(0),
            dtype=torch.bool,
            device=gaussians.combined_hash.device,
        )
        ancestor_mask[all_indices] = True

        return ancestor_mask


    def build_parent_child_relationships(self, with_optimizer_tensor):
        """
        build the parent/children relationship. Note that new gaussians/tensors in optimizer will be created/sorted.
        """

        # logging.debug(f"range: {range(self.max_voxel_level, 0, -1)}")
        self.voxel_gaussian_array.print_hash()
        self.voxel_gaussian_array.assert_is_valid()

        # Iterate from max_voxel_level down to 1
        for level in range(self.max_voxel_level, 0, -1):
            # logging.debug(f"---------- --------- current level ---------: {level}")

            # Step 1: Identify children at the current level
            children_mask = self.voxel_gaussian_array.nearest_voxel_levels == level
            children_indices = children_mask.nonzero(as_tuple=False).squeeze()

            # tensor_debug_print("children_indices", children_indices)

            if children_indices.numel() == 0:
                logging.debug(f"No children found at level {level}. Skipping.")
                continue  # No gaussians at this level

            # Step 2: Compute required parent hashes for these children
            required_parent_levels = (
                self.voxel_gaussian_array.nearest_voxel_levels[children_indices] - 1
            )
            required_parent_relative_index_hash = self.get_parent_relative_index_hash(
                self.voxel_gaussian_array.relative_position_index_hash[
                    children_indices
                ],
                required_parent_levels,
            )
            required_parent_combined_hash = self.get_combined_hash(
                self.voxel_gaussian_array.root_voxel_hash[children_indices],
                required_parent_relative_index_hash,
            )
            assert_sorted(required_parent_combined_hash)
            # tensor_debug_print(
            #     "required_parent_relative_index_hash",
            #     required_parent_relative_index_hash,
            # )
            # tensor_debug_print(
            #     "required_parent_combined_hash", required_parent_combined_hash
            # )

            # Step 3: Assignt the parent_hashes
            self.voxel_gaussian_array.parent_hashes[
                children_indices
            ] = required_parent_combined_hash

            # Step 4: Find unique required parent hashes and map children to them
            (
                unique_required_parent_combined_hash,
                children_to_unique_required_indices,
            ) = torch.unique(required_parent_combined_hash, return_inverse=True)
            # tensor_debug_print(
            #     "children_to_unique_required_indices",
            #     children_to_unique_required_indices,
            # )
            # tensor_debug_print(
            #     "unique_required_parent_combined_hash",
            #     unique_required_parent_combined_hash,
            # )
            assert_sorted(unique_required_parent_combined_hash)

            # Step 5: Identify existing parents at the required level (level - 1)
            existing_parent_mask = self.voxel_gaussian_array.nearest_voxel_levels == (
                level - 1
            )
            existing_parent_combined_hash = self.voxel_gaussian_array.combined_hash[
                existing_parent_mask
            ]
            assert_sorted(existing_parent_combined_hash)
            existing_parent_indices = existing_parent_mask.nonzero(as_tuple=True)[0]
            # tensor_debug_print(
            #     "existing_parent_combined_hash", existing_parent_combined_hash
            # )
            # tensor_debug_print("existing_parent_indices", existing_parent_indices)

            # Step 6: Check which required parents already exist
            # Use searchsorted to find insertion indices
            found_unique_required_in_existing_indices = torch.searchsorted(
                existing_parent_combined_hash, unique_required_parent_combined_hash
            )

            # Create a mask to check if the found indices actually match the required hashes
            tensor_distribution_debug_print(
                "existing_parent_combined_hash", existing_parent_combined_hash
            )
            tensor_distribution_debug_print(
                "found_unique_required_in_existing_indices",
                found_unique_required_in_existing_indices,
            )
            # Step 1: Mask out-of-bounds matches
            valid_idx_mask = (
                found_unique_required_in_existing_indices
                < existing_parent_combined_hash.size(0)
            )

            # Create a mask over all unique hashes (same length as `unique_required_parent_combined_hash`)
            full_found_mask = torch.zeros_like(
                unique_required_parent_combined_hash, dtype=torch.bool
            )

            # Only update entries that are valid
            valid_indices = found_unique_required_in_existing_indices[valid_idx_mask]
            valid_required_hashes = unique_required_parent_combined_hash[valid_idx_mask]

            # For those, compare if actual match exists
            full_found_mask[valid_idx_mask] = (
                existing_parent_combined_hash[valid_indices] == valid_required_hashes
            )
            found_unique_required_in_existing_mask = full_found_mask

            # Now indexing is safe
            children_with_existing_parents_mask = full_found_mask[
                children_to_unique_required_indices
            ]
            children_with_existing_parents = children_indices[
                children_with_existing_parents_mask
            ]
            children_without_existing_parents = children_indices[
                ~children_with_existing_parents_mask
            ]
            assert_sorted(children_with_existing_parents)
            assert_sorted(children_without_existing_parents)
            # tensor_debug_print(
            #     "children_with_existing_parents", children_with_existing_parents
            # )
            # tensor_debug_print(
            #     "children_without_existing_parents", children_without_existing_parents
            # )

            # Step 6: Assign existing parents to corresponding children
            if children_with_existing_parents_mask.any():
                # Indices of unique_required_parent_combined_hash that exist
                found_existing_indices = found_unique_required_in_existing_indices[
                    found_unique_required_in_existing_mask
                ]
                # Get the corresponding parent indices in self.voxel_gaussian_array
                found_parent_indices = existing_parent_indices[found_existing_indices]
                # tensor_debug_print("found_parent_indices", found_parent_indices)
                # tensor_debug_print("found_existing_indices", found_existing_indices)

                # Assign children to parents based on relative position index
                existing_rel_pos = (
                    self.get_relative_position_index_parent_level(
                        self.voxel_gaussian_array.relative_position_index_hash[
                            children_with_existing_parents
                        ],
                        self.voxel_gaussian_array.nearest_voxel_levels[
                            children_with_existing_parents
                        ]
                        - 1,
                    )
                    - 1
                )  # Adjust to 0-based index
                # tensor_debug_print("existing_rel_pos", existing_rel_pos)

                assert (
                    (existing_rel_pos >= 0) & (existing_rel_pos < 8)
                ).all(), "relative_position_index out of bounds"

                _, children_to_unique_existing = torch.unique(
                    children_to_unique_required_indices[
                        children_with_existing_parents_mask
                    ],
                    dim=0,
                    return_inverse=True,
                )
                _, children_to_unique_new_indices = torch.unique(
                    children_to_unique_required_indices[
                        ~children_with_existing_parents_mask
                    ],
                    dim=0,
                    return_inverse=True,
                )
                assert_sorted(children_to_unique_existing)
                assert_sorted(children_to_unique_new_indices)

                self.voxel_gaussian_array.children_hashes[
                    found_parent_indices[children_to_unique_existing],
                    existing_rel_pos,
                ] = self.voxel_gaussian_array.combined_hash[
                    children_with_existing_parents
                ]

                # logging.debug(
                #     f"Assigned {children_with_existing_parents.size(0)} children to existing parents."
                # )

                # logging.debug("------- Existing ---------A summary here --------")
                # self.voxel_gaussian_array.print_hash()

            # Step 7: Handle children without existing parents
            if children_without_existing_parents.numel() != 0:
                # Step 8: Identify unique new parent hashes required
                unique_new_parent_combined_hash = unique_required_parent_combined_hash[
                    ~found_unique_required_in_existing_mask
                ]

                num_new_parents = unique_new_parent_combined_hash.size(0)
                # logging.debug("Number of new parents to create: {num_new_parents}")

                # Step 10: Aggregate attributes for new parents
                sum_translations = torch.zeros(
                    (num_new_parents, 3),
                    device=children_without_existing_parents.device,
                )
                sum_scales = torch.zeros(
                    (num_new_parents,), device=children_without_existing_parents.device
                )
                sum_colors = torch.zeros(
                    (num_new_parents, self.voxel_gaussian_array.color.size(1)),
                    device=children_without_existing_parents.device,
                )
                sum_opacity = torch.zeros(
                    (num_new_parents,), device=children_without_existing_parents.device
                )

                # Aggregate translations
                sum_translations.index_add_(
                    0,
                    children_to_unique_new_indices,
                    self.voxel_gaussian_array.voxel_based_translations[
                        children_without_existing_parents
                    ],
                )

                # Aggregate scales
                sum_scales.index_add_(
                    0,
                    children_to_unique_new_indices,
                    self.voxel_gaussian_array.voxel_based_scales[
                        children_without_existing_parents
                    ],
                )

                # Aggregate colors
                sum_colors.index_add_(
                    0,
                    children_to_unique_new_indices,
                    self.voxel_gaussian_array.color[
                        children_without_existing_parents
                    ].float(),
                )

                # Aggregate scales
                sum_opacity.index_add_(
                    0,
                    children_to_unique_new_indices,
                    self.voxel_gaussian_array.opacity[
                        children_without_existing_parents
                    ],
                )

                # Compute averages
                counts_new_parents = (
                    torch.bincount(
                        children_to_unique_new_indices, minlength=num_new_parents
                    )
                    .unsqueeze(1)
                    .float()
                )
                avg_translations = sum_translations / counts_new_parents
                avg_scales = (sum_scales / counts_new_parents.squeeze())[..., None]
                avg_colors = (sum_colors / counts_new_parents).round().long()
                avg_opacity = (sum_opacity / counts_new_parents.squeeze())[..., None]

                # tensor_debug_print("avg_translations", avg_translations)
                # tensor_debug_print("avg_scales", avg_scales)
                # tensor_debug_print("avg_colors", avg_colors)

                # Step 11: Decode new parent combined hashes to get root_voxel_hash and relative_position_index_hash
                (
                    unique_new_parent_root_voxel_hash,
                    unique_new_parent_relative_position_index_hash,
                ) = self.get_root_voxel_hash_and_relative_position_index_hash(
                    unique_new_parent_combined_hash
                )

                # Step 12: Create new parent gaussians
                new_parent_gaussians = VoxelGaussianArray.from_tensors(
                    combined_hash=unique_new_parent_combined_hash,
                    root_voxel_hash=unique_new_parent_root_voxel_hash,
                    relative_position_index_hash=unique_new_parent_relative_position_index_hash,
                    nearest_voxel_levels=torch.full(
                        (num_new_parents,),
                        level - 1,
                        dtype=torch.long,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                    voxel_based_translations=avg_translations,
                    voxel_based_scales=avg_scales,
                    color=avg_colors,
                    opacity=avg_opacity,
                    parent_hashes=torch.full(
                        (num_new_parents,),
                        -1,
                        dtype=torch.long,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                    children_hashes=torch.full(
                        (num_new_parents, 8),
                        -1,
                        dtype=torch.long,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                    lod_pixel=torch.full(
                        (num_new_parents,),
                        0,
                        dtype=torch.float32,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                    lod_visible=torch.full(
                        (num_new_parents,),
                        False,
                        dtype=torch.bool,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                    lod_visible_counter=torch.full(
                        (num_new_parents,),
                        0,
                        dtype=torch.long,
                        device=self.voxel_gaussian_array.combined_hash.device,
                    ),
                )

                if not with_optimizer_tensor:
                    # tensor_debug_print(
                    #     "self.voxel_gaussian_array.voxel_based_scales",
                    #     self.voxel_gaussian_array.voxel_based_scales,
                    # )
                    # tensor_debug_print(
                    #     "new_parent_gaussians.voxel_based_scales",
                    #     new_parent_gaussians.voxel_based_scales,
                    # )
                    self.voxel_gaussian_array = cat_gaussian_array(
                        self.voxel_gaussian_array, new_parent_gaussians
                    )
                else:
                    new_parent_tensor_dict = (
                        self.create_new_tensor_dict_from_voxel_gaussian_array(
                            new_parent_gaussians
                        )
                    )
                    self.cat_voxel_gaussian_array_and_tensors(
                        new_parent_gaussians, new_parent_tensor_dict
                    )

                # Step 14: Assign children to new parents
                # Find the indices of new parents in the updated self.voxel_gaussian_array
                original_N = (
                    self.voxel_gaussian_array.combined_hash.size(0) - num_new_parents
                )
                new_parent_indices = torch.arange(
                    original_N,
                    original_N + num_new_parents,
                    device=self.voxel_gaussian_array.combined_hash.device,
                )
                # tensor_debug_print("new_parent_indices", new_parent_indices)

                # Determine relative positions for children
                new_rel_pos = (
                    self.get_relative_position_index_parent_level(
                        self.voxel_gaussian_array.relative_position_index_hash[
                            children_without_existing_parents
                        ],
                        self.voxel_gaussian_array.nearest_voxel_levels[
                            children_without_existing_parents
                        ]
                        - 1,
                    )
                    - 1
                )  # Adjust to 0-based index

                assert (
                    (new_rel_pos >= 0) & (new_rel_pos < 8)
                ).all(), "relative_position_index out of bounds"

                # Assign children to their respective new parents
                self.voxel_gaussian_array.children_hashes[
                    new_parent_indices[children_to_unique_new_indices], new_rel_pos
                ] = self.voxel_gaussian_array.combined_hash[
                    children_without_existing_parents
                ]

                # logging.debug(
                #     f"Assigned {children_without_existing_parents.size(0)} children to new parents."
                # )

                # Step 15: sort
                if not with_optimizer_tensor:
                    self.voxel_gaussian_array = self.sort_gaussians(
                        self.voxel_gaussian_array
                    )
                else:
                    self.sort_voxel_gaussian_array_and_tensors()

                # logging.debug(f"------- Level {level} Processing Complete ---------")
                # self.voxel_gaussian_array.print_hash()

        # TODO (yu zhang): debug
        # tensor_debug_print("self.voxel_gaussian_array.nearest_voxel_levels", self.voxel_gaussian_array.nearest_voxel_levels)
        self.voxel_gaussian_array.voxel_based_scales = self.get_voxel_sphere_radius(
            self.voxel_gaussian_array.nearest_voxel_levels
        ).unsqueeze(1)
        self.voxel_gaussian_array.voxel_based_translations = self.get_voxel_center(
            self.voxel_gaussian_array.combined_hash
        )

        # Step 16: print
        logging.debug(f"------- Final Sorted Gaussians ---------")
        self.voxel_gaussian_array.print_hash()

    def init_optimizable_tensor_given_voxel_gaussian_array(self):
        """
        Init the xyz, etc based on the voxel_gaussian_array
        """
        num_of_gaussians = self.voxel_gaussian_array.voxel_based_translations.shape[0]
        # logging.debug(f"Number of points at initialisation : {num_of_gaussians}")

        # quaternion store as wxyz
        rots = torch.zeros((num_of_gaussians, 4), device="cuda")
        rots[:, 0] = 1

        # 初始化每个点的不透明度为0.1（通过inverse_sigmoid转换）
        opacities = self.inverse_opacity_activation(self.voxel_gaussian_array.opacity)

        # 初始化存储球谐系数的张量，每个颜色通道有(max_sh_degree + 1) ** 2个球谐系数
        features = (
            torch.zeros(
                (
                    self.voxel_gaussian_array.color.shape[0],
                    3,
                    (self.max_sh_degree + 1) ** 2,
                )
            )
            .float()
            .cuda()
        )
        # set color SH to only 1 color DC part.
        features[:, :3, 0] = self.voxel_gaussian_array.color
        features[:, 3:, 1:] = 0.0

        # 将以上计算的参数设置为模型的可训练参数
        self._xyz = nn.Parameter(
            self.voxel_gaussian_array.voxel_based_translations.clone().detach().requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.log(self.voxel_gaussian_array.voxel_based_scales).requires_grad_(True)
        )

        # Disable roation to be learnable
        # self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._rotation = rots.clone().detach()
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def create_from_pcd(
        self, pcd: BasicPointCloud, cam_infos: int, spatial_lr_scale: float
    ):
        """
        从点云数据初始化模型参数。

        :param pcd: 点云数据，包含点的位置和颜色。
        :param spatial_lr_scale: 空间学习率缩放因子，影响位置参数的学习率。
        """
        print("Start create from pcd")

        self.spatial_lr_scale = spatial_lr_scale
        # 将点云的位置和颜色数据从numpy数组转换为PyTorch张量，并传送到CUDA设备上
        fused_translation = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())

        # distCUDA2 is in sample knn
        # 计算点云中每个点到其最近的k个点的平均距离的平方，用于确定高斯的尺度参数
        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()),
            0.0000001,
        )

        # Set the voxel based scales
        dist = torch.sqrt(dist2)
        raw_opacity = 0.1 * torch.ones(
            (dist.size(0), 1), dtype=torch.float, device="cuda"
        )
        self.voxel_gaussian_array = self.create_unsorted_voxel_gaussian_array(
            2 * dist, fused_translation, raw_opacity
        )
        self.voxel_gaussian_array.color = fused_color

        self.voxel_gaussian_array.assert_is_valid()

        self.voxel_gaussian_array = self.sort_and_deduplicate_voxels(
            self.voxel_gaussian_array
        )

        self.voxel_gaussian_array.assert_is_valid()

        self.exposure_mapping = {
            cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)
        }

        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

        self.build_parent_child_relationships(with_optimizer_tensor=False)

        self.init_optimizable_tensor_given_voxel_gaussian_array()

        unique_voxels, inverse_indices = torch.unique(
            self.voxel_gaussian_array.combined_hash, dim=0, return_inverse=True
        )

        occurrences = torch.bincount(inverse_indices)

        # TODO(yu zhang): We shold not see duplicate voxel any more?
        duplicate_voxel_mask = occurrences[inverse_indices] > 1
        # logging.debug(f"duplicate_combined_hash_voxel_mask.true: {duplicate_voxel_mask.sum()}")

        self.get_duplicate_voxel_mask()

        # tensor_debug_print("self._xyz", self._xyz)
        # tensor_debug_print("self._scaling", self._scaling)

    def print_scaling(self):
        logging.debug("----------print_scaling start----------")
        tensor_debug_print("self._xyz", self._xyz)
        tensor_debug_print("self._scaling", self._scaling)
        self.voxel_gaussian_array.print_size()
        logging.debug("----------print_scaling end----------")

    def training_setup(self, training_args):
        """
        设置训练参数，包括初始化用于累积梯度的变量，配置优化器，以及创建学习率调度器

        :param training_args: 包含训练相关参数的对象。
        """

        # 设置在训练过程中，用于密集化处理的3D高斯点的比例
        self.percent_dense = training_args.percent_dense

        # 初始化用于累积3D高斯中心点位置梯度的张量，用于之后判断是否需要对3D高斯进行克隆或切分
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        # 配置各参数的优化器，包括指定参数、学习率和参数名称
        l = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {
                "params": [self._features_dc],
                "lr": training_args.feature_lr,
                "name": "f_dc",
            },
            {
                "params": [self._features_rest],
                "lr": training_args.feature_lr / 20.0,
                "name": "f_rest",
            },
            {
                "params": [self._opacity],
                "lr": training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr,
                "name": "rotation",
            },
        ]

        # 创建优化器，这里使用Adam优化器
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        # 创建学习率调度器，用于对中心点位置的学习率进行调整
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

        self.exposure_scheduler_args = get_expon_lr_func(
            training_args.exposure_lr_init,
            training_args.exposure_lr_final,
            lr_delay_steps=training_args.exposure_lr_delay_steps,
            lr_delay_mult=training_args.exposure_lr_delay_mult,
            max_steps=training_args.iterations,
        )

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        for param_group in self.exposure_optimizer.param_groups:
            param_group["lr"] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            # 找到名为"xyz"的参数组，即3D高斯分布中心位置的参数
            if param_group["name"] == "xyz":
                # ??? lr is only based on xyz? Maybe also exposure, depth, etc.
                # 使用xyz_scheduler_args函数（一个根据迭代次数返回学习率的调度函数）计算当前迭代次数的学习率
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr

    def construct_list_of_attributes(self):
        # TODO(yu) not sure if works
        l = ["voxel_level", "x", "y", "z", "nx", "ny", "nz"]
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def reset_opacity(self):
        """
        重置不透明度参数。这个方法将所有的不透明度值设置为一个较小的值(但不是0),以避免在训练过程中因为不透明度过低而导致的问题。
        """
        # Set a low opacities. more solid? hold for now?
        opacities_new = self.inverse_opacity_activation(
            torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01)
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        print("Function load_ply called")

        plydata = PlyData.read(path)

        # TODO(yu): not sure if works
        voxel_level = np.asarray(plydata.elements[0]["voxel_level"])[..., np.newaxis]

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_rest_")
        ]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1)
        )

        scale_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("scale_")
        ]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")
        ]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(
            torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True)
        )

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        """
        将指定的参数张量替换到优化器中，这主要用于更新模型的某些参数（例如不透明度）并确保优化器使用新的参数值。

        :param tensor: 新的参数张量。
        :param name: 参数的名称，用于在优化器的参数组中定位该参数。
        :return: 包含已更新参数的字典。
        """
        # python copy the parameter to l and pass to Adam
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        """
        删除不符合要求的3D高斯分布在优化器中对应的参数

        :param mask: 一个布尔张量,表示需要保留的3D高斯分布。
        :return: 更新后的可优化张量字典。
        """
        # python copy the parameter to l and pass to Adam
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                # 更新优化器状态
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                # 删除旧状态并更新参数
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True))
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        """
        删除不符合要求的3D高斯分布。

        :param mask: 一个布尔张量,表示需要删除的3D高斯分布。
        """
        logging.debug("prune_points")

        # 生成有效点的掩码并更新优化器中的参数
        valid_points_mask = ~mask
        self.voxel_gaussian_array = get_gaussian_array(
            self.voxel_gaussian_array, valid_points_mask
        )

        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        # 更新各参数
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # 更新累积梯度和其他相关张量
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def print_tensor_sizes_in_optimizer(self):
        """
        Print the size of all tensors managed by the optimizer, including
        trainable parameters and frozen tensors.
        """
        logging.debug("print_tensor_sizes_in_optimizer")

        for group in self.optimizer.param_groups:
            if len(group["params"]) != 1:
                logging.debug(
                    f"print_tensor_sizes_in_optimizer: param group '{group.get('name')}' "
                    f"expected exactly 1 param, found {len(group['params'])}"
                )
                continue

            param = group["params"][0]
            group_name = group.get("name", "<unnamed>")
            logging.info(f"Group '{group_name}': param size = {tuple(param.data.shape)}")

            state = self.optimizer.state.get(param, None)
            if state is not None:
                for buffer_name in ["exp_avg", "exp_avg_sq"]:
                    if buffer_name in state:
                        logging.info(
                            f"  state['{buffer_name}']: size = {tuple(state[buffer_name].shape)}"
                        )
                    else:
                        logging.info(
                            f"  state['{buffer_name}']: not found"
                        )
            else:
                logging.info(f"  no optimizer state (possibly frozen tensor)")

    def cat_tensors_to_optimizer(self, tensors_dict):
        """
        将新的参数张量添加到优化器的参数组中
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def sort_tensors_in_optimizer(self, sorted_indices):
        """
        Reorder all optimizer parameters and their state according to the given
        sorted_indices. Returns a dictionary of the updated parameter references,
        keyed by group["name"].

        Supports both trainable parameters (with optimizer state) and frozen tensors.
        """
        logging.debug("sort_tensors_in_optimizer")
        with torch.no_grad():
            optimizable_tensors = {}

            for group in self.optimizer.param_groups:
                if len(group["params"]) != 1:
                    logging.debug(
                        f"sort_tensors_in_optimizer: param group '{group.get('name')}' "
                        f"expected exactly 1 param, found {len(group['params'])}"
                    )
                    sys.exit(1)

                param = group["params"][0]
                group_name = group.get("name", "<unnamed>")
                old_size = param.data.shape[0]

                # if old_size != sorted_indices.shape[0]:
                #     logging.debug(
                #         f"sort_tensors_in_optimizer: Parameter '{group_name}' size "
                #         f"({old_size}) does not match sorted_indices size "
                #         f"({sorted_indices.shape[0]})."
                #     )
                #     sys.exit(1)

                # Sort the param data
                param.data = param.data[sorted_indices]

                # Check if there's optimizer state (i.e., param was trainable)
                state = self.optimizer.state.get(param, None)

                if state is not None:
                    for buffer_name in ["exp_avg", "exp_avg_sq"]:
                        if buffer_name not in state:
                            logging.debug(
                                f"sort_tensors_in_optimizer: Missing '{buffer_name}' in optimizer "
                                f"state for group '{group_name}'."
                            )
                            sys.exit(1)

                        if state[buffer_name].shape[0] != old_size:
                            logging.debug(
                                f"sort_tensors_in_optimizer: In group '{group_name}', the "
                                f"optimizer state '{buffer_name}' has shape[0] = "
                                f"{state[buffer_name].shape[0]}, but the param size is {old_size}."
                            )
                            sys.exit(1)

                        # Reorder optimizer states
                        state[buffer_name] = state[buffer_name][sorted_indices]

                else:
                    logging.debug(
                        f"sort_tensors_in_optimizer: No optimizer state found for group '{group_name}'. "
                        f"This might be a frozen tensor (e.g., .clone().detach()), which is OK."
                    )

                optimizable_tensors[group_name] = param

            return optimizable_tensors

    def densification_postfix(self, selected_pts_mask):
        """
        Handles the post-processing of newly created 3D Gaussian distributions.
        This function updates the voxel_gaussian_array and the optimizable tensors in the model.
        """

        logging.debug("----- densification_postfix ----------")

        num_children_per_parent = 4

        new_xyz = self._xyz[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )
        new_features_dc = self._features_dc[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )
        new_features_rest = self._features_rest[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )
        new_opacities = self._opacity[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )
        new_scaling = self._scaling[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )
        new_rotation = self._rotation[selected_pts_mask].repeat_interleave(
            num_children_per_parent, dim=0
        )

        # **Step 2: Generate the new voxel array**
        new_voxel_array = self.create_unsorted_voxel_gaussian_array_children_only(
            selected_pts_mask
        )

        # TODO(yu zhang): i'm not sure if this is correct
        new_xyz = (
            new_voxel_array.voxel_based_translations
        )  # Replace translation with voxel-based translations
        new_scaling = torch.log(
            new_voxel_array.voxel_based_scales
        )  # Replace scaling with voxel-based scales

        tensor_dict = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }

        logging.debug(
            f"array.voxel_based_scales.size: {new_voxel_array.voxel_based_scales.size()}"
        )
        logging.debug(
            f"self.voxel_gaussian_array.voxel_based_scales.size: {self.voxel_gaussian_array.voxel_based_scales.size()}"
        )

        self.cat_voxel_gaussian_array_and_tensors(new_voxel_array, tensor_dict)
        self.voxel_gaussian_array.assert_is_valid()

        self.sort_voxel_gaussian_array_and_tensors()

        logging.debug("----- densification_postfix complete ----------")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        """
        对那些梯度超过一定阈值且尺度大于一定阈值的3D高斯进行分割操作。
        这意味着这些高斯可能过于庞大，覆盖了过多的空间区域，需要分割成更小的部分以提升细节。
        """

        logging.debug("----- densify_and_split ----------")
        self.voxel_gaussian_array.count_and_save_children(self.debug_output_path)

        # Voxel process after densification
        exp_scaling = torch.exp(self._scaling)
        original_exp_scaling = exp_scaling.squeeze(1)
        # tensor_debug_print("exp_scaling", exp_scaling)

        original_voxel_nearest_level = self.voxel_gaussian_array.nearest_voxel_levels
        original_voxel_based_scalings = (
            self.voxel_gaussian_array.voxel_based_scales.squeeze(1)
        )
        original_voxel_based_translation = (
            self.voxel_gaussian_array.voxel_based_translations
        )
        original_voxel_length = self.get_voxel_length(original_voxel_nearest_level)

        # tensor_debug_print("exp_scaling", exp_scaling)
        # tensor_debug_print(
        #     "original_voxel_based_scalings", original_voxel_based_scalings
        # )
        current_scaling_to_original_scaling_ratios = (
            original_exp_scaling / original_voxel_based_scalings
        )
        # tensor_debug_print(
        #     "current_scaling_to_original_scaling_ratios",
        #     current_scaling_to_original_scaling_ratios,
        # )

        voxel_with_large_scaling_mask = torch.where(
            current_scaling_to_original_scaling_ratios >= 1.35, True, False
        )
        # tensor_debug_print(
        #     "voxel_with_large_scaling_mask", voxel_with_large_scaling_mask
        # )
        logging.debug(
            f"voxel_with_large_scaling_mask true, {voxel_with_large_scaling_mask.sum().item()}"
        )
        tensor_debug_print(
            "voxel_with_large_scaling_mask", voxel_with_large_scaling_mask
        )
        visible_large_scaling_mask = torch.logical_and(
            voxel_with_large_scaling_mask, self.voxel_gaussian_array.lod_visible
        )
        logging.debug(
            f"visible_large_scaling_mask true, {visible_large_scaling_mask.sum().item()}"
        )
        tensor_debug_print("visible_large_scaling_mask", visible_large_scaling_mask)

        # TODO(yu zhang): let's divided by 2 now. Maybe 4 is better.

        diff_translation = self._xyz - original_voxel_based_translation
        diff_translation_voxel_length = original_voxel_length / 1
        diff_translation_voxel_length = diff_translation_voxel_length[:, None]
        tensor_debug_print("diff_translation", diff_translation)
        tensor_distribution_debug_print("diff_translation", diff_translation)
        tensor_debug_print("diff_translation_voxel_length", diff_translation_voxel_length)
        tensor_distribution_debug_print(
            "diff_translation_voxel_length", diff_translation_voxel_length
        )
        diff_translation_voxel_index = torch.round(
            diff_translation / diff_translation_voxel_length
        ).long()

        # Compute L2 norm for each index
        moved_norms = [
            round(torch.tensor(t, dtype=torch.float32).norm().item(), 2)
            for t in diff_translation_voxel_index.tolist()
        ]

        # Count occurrences by norm and print
        moved_norm_distribution = Counter(moved_norms)
        logging.debug(
            "Distribution of diff_translation_voxel_index norms: "
            + ", ".join(
                f"{norm}: {count}"
                for norm, count in sorted(moved_norm_distribution.items())
            )
        )

        # visible_voxel_still_mask
        voxel_still_mask = (diff_translation_voxel_index == 0).all(dim=1)
        logging.debug(f"voxel_still_mask true, {voxel_still_mask.sum().item()}")
        tensor_debug_print("voxel_still_mask", voxel_still_mask)
        visible_voxel_still_mask = torch.logical_and(
            voxel_still_mask, self.voxel_gaussian_array.lod_visible
        )

        # visible_voxel_moved_mask
        voxel_moved_mask = (diff_translation_voxel_index != 0).any(dim=1)
        logging.debug(f"voxel_moved_mask true, {voxel_moved_mask.sum().item()}")
        tensor_debug_print("voxel_moved_mask", voxel_moved_mask)
        visible_voxel_moved_mask = torch.logical_and(
            voxel_moved_mask, self.voxel_gaussian_array.lod_visible
        )
        logging.debug(
            f"visible_voxel_moved_mask true, {visible_voxel_moved_mask.sum().item()}"
        )
        tensor_debug_print("visible_voxel_moved_mask", visible_voxel_moved_mask)

        # visible_voxel_greatly_moved_mask
        move_threshold = 2
        voxel_greatly_moved_mask = diff_translation_voxel_index.abs().sum(dim=1) > move_threshold
        logging.debug(
            f"voxel_greatly_moved_mask true, {voxel_greatly_moved_mask.sum().item()}"
        )
        tensor_debug_print("voxel_greatly_moved_mask", voxel_greatly_moved_mask)
        visible_voxel_greatly_moved_mask = torch.logical_and(
            voxel_greatly_moved_mask, self.voxel_gaussian_array.lod_visible
        )
        logging.debug(
            f"visible_voxel_greatly_moved_mask true, {visible_voxel_greatly_moved_mask.sum().item()}"
        )
        tensor_debug_print(
            "visible_voxel_greatly_moved_mask", visible_voxel_greatly_moved_mask
        )

        # visible_voxel_slightly_moved_mask. It should move but not greatly.
        voxel_slightly_moved_mask = torch.logical_and(
            voxel_moved_mask, diff_translation_voxel_index.abs().sum(dim=1) <= move_threshold
        )
        logging.debug(
            f"voxel_slightly_moved_mask true, {voxel_slightly_moved_mask.sum().item()}"
        )
        tensor_debug_print("voxel_slightly_moved_mask", voxel_slightly_moved_mask)
        visible_voxel_slightly_moved_mask = torch.logical_and(
            voxel_slightly_moved_mask, self.voxel_gaussian_array.lod_visible
        )
        logging.debug(
            f"visible_voxel_slightly_moved_mask true, {visible_voxel_slightly_moved_mask.sum().item()}"
        )
        tensor_debug_print(
            "visible_voxel_slightly_moved_mask", visible_voxel_slightly_moved_mask
        )

        # Even still voxle has a diff sign
        diff_translation_voxel_index_sign = torch.sign(
            self._xyz - original_voxel_based_translation
        ).long()
        tensor_debug_print(
            "diff_translation_voxel_index_sign", diff_translation_voxel_index_sign
        )

        # Extract points that satisfy the gradient condition
        # Padded grad should have same size/demension of the point.
        # padded_grad = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        # padded_grad[: grads.shape[0]] = grads.squeeze()
        # tensor_debug_print("padded_grad", padded_grad)
        # selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)

        #             Small              Large
        # Still       Nothing            Split, -r
        # Slightly    Split, -r, -o      Split, -r, -o
        # Greatly     -child, -r, -o     -child, -r, -o

        # For all visible moved or large scaling, we should reduce its scale
        visible_moved_or_large_scaling_mask = torch.logical_or(
            visible_voxel_moved_mask, visible_large_scaling_mask
        )
        self._scaling[visible_moved_or_large_scaling_mask] = torch.log(
            original_exp_scaling[visible_moved_or_large_scaling_mask].unsqueeze(1)
            * 3
            / 4
        )

        # For all visible moved, we should reduce its opacity
        # Mainly copy the reset_opacity to reset the opacity for these gaussians?
        # self._opacity[visible_voxel_moved_mask] = self._opacity[visible_voxel_moved_mask]/2
        original_opacities = self.get_opacity.clone()
        original_opacities[visible_voxel_moved_mask] = torch.clamp(
            original_opacities[visible_voxel_moved_mask] - 0.05, min=0.01
        )
        opacities_new = self.inverse_opacity_activation(original_opacities)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

        # We should split the slightly moved or still large ones.
        visible_still_large_or_slightly_moved_mask = torch.logical_or(
            torch.logical_and(visible_voxel_still_mask, visible_large_scaling_mask),
            visible_voxel_slightly_moved_mask,
        )
        logging.debug(
            f"visible_still_large_or_slightly_moved_mask true, {visible_still_large_or_slightly_moved_mask.sum().item()}"
        )
        tensor_debug_print(
            "visible_large_or_slightly_moved_mask",
            visible_still_large_or_slightly_moved_mask,
        )

        # !!!! what if large and also greatly moved?

        # TODO(yu zhang): lets assume the new-add the remaining is 1:3. Just a simple form
        selected_pts_new_add_scaling = (
            exp_scaling[visible_still_large_or_slightly_moved_mask] / 4
        )
        selected_pts_new_add_voxel_length = original_voxel_length[
            visible_still_large_or_slightly_moved_mask
        ]
        selected_pts_new_add_levels = original_voxel_nearest_level[
            visible_still_large_or_slightly_moved_mask
        ]
        selected_pts_new_add_features_dc = self._features_dc[
            visible_still_large_or_slightly_moved_mask
        ]
        selected_pts_new_add_features_rest = self._features_rest[
            visible_still_large_or_slightly_moved_mask
        ]
        selected_pts_new_add_raw_opacity = self.get_opacity[
            visible_still_large_or_slightly_moved_mask
        ]
        # tensor_debug_print(
        #     "original_voxel_based_translation[selected_pts_mask]",
        #     original_voxel_based_translation[selected_pts_mask],
        # )
        # tensor_debug_print(
        #     "diff_translation_voxel_index_sign[selected_pts_mask]",
        #     diff_translation_voxel_index_sign[selected_pts_mask],
        # )
        # tensor_debug_print(
        #     "selected_pts_new_add_voxel_length", selected_pts_new_add_voxel_length
        # )

        selected_pts_new_add_voxel_based_translation = original_voxel_based_translation[
            visible_still_large_or_slightly_moved_mask
        ] + diff_translation_voxel_index_sign[
            visible_still_large_or_slightly_moved_mask
        ] * selected_pts_new_add_voxel_length.unsqueeze(
            1
        )

        selected_pts_new_add_relative_position_index_hash = (
            self.get_relative_position_index_hash(
                selected_pts_new_add_levels,
                selected_pts_new_add_voxel_based_translation,
            )
        )
        selected_pts_new_add_root_voxel_hash = self.get_voxel_index_as_hash(
            self.get_root_voxel_index(selected_pts_new_add_voxel_based_translation)
        )

        selected_pts_new_add_combined_hash = self.get_combined_hash(
            selected_pts_new_add_root_voxel_hash,
            selected_pts_new_add_relative_position_index_hash,
        )

        # Now lets get the greatly moved children related gaussians first
        visible_voxel_greatly_moved_indices = visible_voxel_greatly_moved_mask.nonzero(
            as_tuple=False
        ).squeeze()
        prune_greatly_moved_children_mask = self.get_mask_for_gaussians_descendants(
            self.voxel_gaussian_array,
            visible_voxel_greatly_moved_indices,
            include_initial_indices=False,
        )
        logging.debug(
            f"prune_greatly_moved_children_mask, true {prune_greatly_moved_children_mask.sum().item()}"
        )
        tensor_debug_print(
            "prune_greatly_moved_children_mask", prune_greatly_moved_children_mask
        )
        prune_greatly_moved_parents_mask = self.get_mask_for_gaussians_ancestors(
            self.voxel_gaussian_array,
            visible_voxel_greatly_moved_indices,
            include_initial_indices=False,
        )
        logging.debug(
            f"prune_greatly_moved_parents_mask, true {prune_greatly_moved_parents_mask.sum().item()}"
        )
        tensor_debug_print(
            "prune_greatly_moved_parents_mask", prune_greatly_moved_parents_mask
        )

        # Reset its voxel based translation and hash
        self.voxel_gaussian_array.voxel_based_translations[
            visible_voxel_greatly_moved_mask
        ] = self.get_nearest_voxel_center(
            original_voxel_nearest_level[visible_voxel_greatly_moved_mask],
            self._xyz[visible_voxel_greatly_moved_mask],
        )
        self.voxel_gaussian_array.relative_position_index_hash[
            visible_voxel_greatly_moved_mask
        ] = self.get_relative_position_index_hash(
            original_voxel_nearest_level[visible_voxel_greatly_moved_mask],
            self.voxel_gaussian_array.voxel_based_translations[
                visible_voxel_greatly_moved_mask
            ],
        )
        self.voxel_gaussian_array.root_voxel_hash[
            visible_voxel_greatly_moved_mask
        ] = self.get_voxel_index_as_hash(
            self.get_root_voxel_index(
                self.voxel_gaussian_array.voxel_based_translations[
                    visible_voxel_greatly_moved_mask
                ]
            )
        )
        self.voxel_gaussian_array.combined_hash[
            visible_voxel_greatly_moved_mask
        ] = self.get_combined_hash(
            self.voxel_gaussian_array.root_voxel_hash[visible_voxel_greatly_moved_mask],
            self.voxel_gaussian_array.relative_position_index_hash[
                visible_voxel_greatly_moved_mask
            ],
        )

        logging.debug("Before prune_points in densify_and_split")
        self.print_scaling()
        self.print_tensor_sizes_in_optimizer()

        # voxel array is not sorted anymore and contains duplicate
        prune_greatly_moved_children_or_parents_mask = torch.logical_or(
            prune_greatly_moved_children_mask, prune_greatly_moved_parents_mask
        )
        prune_greatly_moved_children_or_parents_or_itself_mask = torch.logical_or(
            prune_greatly_moved_children_or_parents_mask,
            visible_voxel_greatly_moved_mask,
        )
        self.prune_points(prune_greatly_moved_children_or_parents_or_itself_mask)

        logging.debug("After prune_points in densify_and_split")
        self.print_scaling()
        self.print_tensor_sizes_in_optimizer()


        self.sort_and_deduplicate_voxels_and_tensors()

        selectred_pts_new_add_in_existing_hash_indices = torch.searchsorted(
            self.voxel_gaussian_array.combined_hash, selected_pts_new_add_combined_hash
        )
        # tensor_debug_print("selected_pts_new_add_combined_hash", selected_pts_new_add_combined_hash)
        # tensor_debug_print("selectred_pts_new_add_in_existing_hash_indices", selectred_pts_new_add_in_existing_hash_indices)
        # tensor_debug_print("self.voxel_gaussian_array.combined_hash", self.voxel_gaussian_array.combined_hash)

        # Prevent out-of-bounds access by masking first
        valid_mask = (
            selectred_pts_new_add_in_existing_hash_indices
            < self.voxel_gaussian_array.combined_hash.size(0)
        )

        # Now apply the valid_mask before indexing
        valid_indices = selectred_pts_new_add_in_existing_hash_indices[valid_mask]
        valid_hashes = selected_pts_new_add_combined_hash[valid_mask]

        # Safe comparison after masking
        existing_match = (
            self.voxel_gaussian_array.combined_hash[valid_indices] == valid_hashes
        )

        # Reconstruct the full existing_mask (all False by default, fill in True where matched)
        existing_mask = torch.zeros_like(
            selectred_pts_new_add_in_existing_hash_indices, dtype=torch.bool
        )
        existing_mask[valid_mask] = existing_match
        logging.debug(
            f"selectred_pts_new_add_in_existing, true {existing_mask.sum().item()}"
        )

        existing_indices = selectred_pts_new_add_in_existing_hash_indices[existing_mask]
        # tensor_debug_print("existing_indices", existing_indices)

        # Mix the existing with new add
        # tensor_debug_print(
        #     "self._scaling[existing_indices]", self._scaling[existing_indices]
        # )
        # tensor_debug_print(
        #     "exp_scaling[existing_indices]", exp_scaling[existing_indices]
        # )
        # tensor_debug_print(
        #     "selected_pts_new_add_scaling[existing_mask]",
        #     selected_pts_new_add_scaling[existing_mask],
        # )
        print(self._scaling.shape, 
              self.get_scaling[existing_indices].shape, 
              selected_pts_new_add_scaling[existing_mask].shape)
        self._scaling[existing_indices] = torch.log(
            self.get_scaling[existing_indices] + selected_pts_new_add_scaling[existing_mask]
        )
        self._features_dc[existing_indices] = (
            self._features_dc[existing_indices]
            + selected_pts_new_add_features_dc[existing_mask] / 4
        )
        self._features_rest[existing_indices] = (
            self._features_rest[existing_indices]
            + selected_pts_new_add_features_rest[existing_mask] / 4
        )

        existing_original_opacities = self.get_opacity.clone()
        existing_original_opacities[existing_indices] = torch.clamp(
            original_opacities[existing_indices] + 0.25, max=0.99
        )
        opacities_new = self.inverse_opacity_activation(original_opacities)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

        # Get unique new_add_mask
        new_add_mask = ~existing_mask
        logging.debug(f"new_add_mask, true {new_add_mask.sum().item()}")

        new_add_combined_hash = selected_pts_new_add_combined_hash[new_add_mask]

        unique_indices = get_unique_indices_jit_safe(new_add_combined_hash)

        full_indices = torch.nonzero(new_add_mask, as_tuple=False).flatten()
        final_selected_indices = full_indices[unique_indices]

        new_add_mask[:] = False  # clear it
        new_add_mask[final_selected_indices] = True

        new_add_voxel_gaussian_array = self.create_unsorted_voxel_gaussian_array(
            selected_pts_new_add_voxel_length[new_add_mask],
            selected_pts_new_add_voxel_based_translation[new_add_mask],
            selected_pts_new_add_raw_opacity[new_add_mask],
        )
        new_add_tensor_dict = self.create_new_tensor_dict_from_voxel_gaussian_array(
            new_add_voxel_gaussian_array
        )

        # TODO(yuzhang): this may be wrong?
        new_add_tensor_dict["scaling"] = torch.log(
            selected_pts_new_add_scaling[new_add_mask]
        )

        new_add_tensor_dict["f_dc"] = selected_pts_new_add_features_dc[new_add_mask]
        new_add_tensor_dict["f_rest"] = selected_pts_new_add_features_rest[new_add_mask]

        # tensor_debug_print(
        #     "new_add_tensor_dict[scaling]", new_add_tensor_dict["scaling"]
        # )
        # tensor_debug_print("new_add_tensor_dict[f_dc]", new_add_tensor_dict["f_dc"])
        # tensor_debug_print("new_add_tensor_dict[f_rest]", new_add_tensor_dict["f_rest"])

        # logging.debug(f"densify_and_split before cat_voxel_gaussian_array_and_tensors")
        self.get_duplicate_voxel_mask()
        self.cat_voxel_gaussian_array_and_tensors(
            new_add_voxel_gaussian_array, new_add_tensor_dict
        )

        # logging.debug(f"densify_and_split after cat_voxel_gaussian_array_and_tensors")
        self.get_duplicate_voxel_mask()

        self.sort_voxel_gaussian_array_and_tensors()
        # logging.debug(f"after sort_voxel_gaussian_array_and_tensors")

        # TODO(yu zhang): seems like just call build_parent_child_relationships is good?
        # logging.debug("densify_and_split before build_parent_child_relationships ----------")
        self.get_duplicate_voxel_mask()
        self.build_parent_child_relationships(with_optimizer_tensor=True)
        # logging.debug("densify_and_split after build_parent_child_relationships ----------")
        self.get_duplicate_voxel_mask()

        # TODO(yu zhang): I'm not sure if this is a good solution:
        self.voxel_gaussian_array.voxel_based_scales = self.get_voxel_sphere_radius(
            self.voxel_gaussian_array.nearest_voxel_levels
        ).unsqueeze(1)
        self.voxel_gaussian_array.voxel_based_translations = self.get_voxel_center(
            self.voxel_gaussian_array.combined_hash
        )

        # TODO: remove this reset temporary? So strange?
        # self._xyz.data.copy_(self.voxel_gaussian_array.voxel_based_translations)
        self._scaling.data.copy_(
            torch.log(self.voxel_gaussian_array.voxel_based_scales)
        )

        self.voxel_gaussian_array.count_and_save_children(self.debug_output_path)

        logging.debug("----- densify_and_split complete ----------")

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        """
        对那些梯度超过一定阈值且尺度小于一定阈值的3D高斯进行克隆操作。
        这意味着这些高斯在空间中可能表示的细节不足，需要通过克隆来增加细节。
        """

        logging.debug("----- densify_and_clone ----------")

        # Extract points that satisfy the gradient condition
        # ??? Needs to look deeper?
        # 建一个掩码，标记满足梯度条件的点。具体来说，对于每个点，计算其梯度的L2范数，如果大于等于指定的梯度阈值，则标记为True，否则标记为False。
        grad_norm = torch.norm(grads, dim=-1)
        tensor_distribution_debug_print("grad_norm", grad_norm)
        selected_pts_mask = torch.where(grad_norm >= grad_threshold, True, False)
        # logging.debug(f"large grad, {selected_pts_mask.sum()}")
        # 在上述掩码的基础上，进一步过滤掉那些缩放（scaling）大于一定百分比（self.percent_dense）的场景范围（scene_extent）的点。这样可以确保新添加的点不会太远离原始数据。
        # selected_pts_mask = torch.logical_and(
        #     selected_pts_mask,
        #     torch.max(self.get_scaling, dim=1).values
        #     <= self.percent_dense * scene_extent,
        # )
        # logging.debug(f"selected_pts_mask true, {selected_pts_mask.sum()}")
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, self.voxel_gaussian_array.lod_visible
        )
        logging.debug(f"visible,large grad norm {selected_pts_mask.sum()}")

        # Should not have children yet. Could have children and expected children's pixel is large enough
        has_children_mask = self.voxel_gaussian_array.has_children_per_gaussian()
        has_no_children_mask = ~has_children_mask
        could_has_children_mask = (
            self.voxel_gaussian_array.nearest_voxel_levels < self.max_voxel_level
        )
        children_lod_pixel_visible_mask = (
            self.voxel_gaussian_array.lod_pixel / 2
            > self.voxel_gaussian_array.target_lod_pixel
        )
        logging.debug(
            f"children_lod_pixel_visible_mask true, {children_lod_pixel_visible_mask.sum()}"
        )
        temp_selected_pts_mask = torch.logical_and(
            selected_pts_mask, has_no_children_mask
        )
        logging.debug(
            f"visible,large grad normhas_children, {temp_selected_pts_mask.sum()}"
        )
        tensor_distribution_debug_print(
            "self.voxel_gaussian_array.lod_pixel[visible,large grad normhas_children]",
            self.voxel_gaussian_array.lod_pixel[temp_selected_pts_mask],
        )

        selected_pts_mask = torch.logical_and(selected_pts_mask, has_no_children_mask)
        logging.debug(
            f"visible,large grad norm  has_no_children, {selected_pts_mask.sum()}"
        )
        tensor_distribution_debug_print(
            "self.voxel_gaussian_array.lod_pixel[visible,large grad norm  has_no_children]",
            self.voxel_gaussian_array.lod_pixel[selected_pts_mask],
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, could_has_children_mask
        )
        tensor_distribution_debug_print(
            "self.voxel_gaussian_array.lod_pixel[visible,large grad norm  has_no_children, could_has_children]",
            self.voxel_gaussian_array.lod_pixel[selected_pts_mask],
        )
        logging.debug(
            f"visible,large grad norm  has_no_children, could_has_children {selected_pts_mask.sum()}"
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, children_lod_pixel_visible_mask
        )
        logging.debug(
            f"visible,large grad norm  has_no_children, could_has_children, children_lod_pixel_visible, {selected_pts_mask.sum()}"
        )

        # 将克隆得到的新高斯分布的属性添加到模型中
        self.densification_postfix(selected_pts_mask)

        logging.debug("----- densify_and_clone complete ----------")

    def update_lod_visible_parent_color_and_scale(self):
        logging.debug("---- update_lod_visible_parent_color_and_scale start ----")

        not_root_voxel_mask = self.voxel_gaussian_array.nearest_voxel_levels != 0
        cur_update_children_mask = self.voxel_gaussian_array.lod_visible.clone()

        for level in range(self.max_voxel_level, 0, -1):
            logging.debug(f"level {level}")
            if not cur_update_children_mask.any():
                break

            cur_valid_update_children_mask = (
                cur_update_children_mask & not_root_voxel_mask
            )
            tensor_debug_print(
                "cur_valid_update_children_mask", cur_valid_update_children_mask
            )
            if not cur_valid_update_children_mask.any():
                break

            cur_to_update_parent_voxel_levels = (
                self.voxel_gaussian_array.nearest_voxel_levels[
                    cur_valid_update_children_mask
                ]
                - 1
            )

            cur_to_update_children_relative_position_index_hash = (
                self.voxel_gaussian_array.relative_position_index_hash[
                    cur_valid_update_children_mask
                ]
            )

            cur_to_update_parent_relative_position_index_hash = (
                self.get_parent_relative_index_hash(
                    cur_to_update_children_relative_position_index_hash,
                    cur_to_update_parent_voxel_levels,
                )
            )

            cur_to_update_parent_root_voxel_hash = (
                self.voxel_gaussian_array.root_voxel_hash[
                    cur_valid_update_children_mask
                ]
            )

            cur_to_update_combined_parent_combined_hash = self.get_combined_hash(
                cur_to_update_parent_root_voxel_hash,
                cur_to_update_parent_relative_position_index_hash,
            )

            cur_to_update_parent_incies = torch.searchsorted(
                self.voxel_gaussian_array.combined_hash,
                cur_to_update_combined_parent_combined_hash,
            )

            valid_parent_mask = (cur_to_update_parent_incies >= 0) & (
                cur_to_update_parent_incies
                < self.voxel_gaussian_array.combined_hash.shape[0]
            )
            if not valid_parent_mask.any():
                break

            cur_to_update_parent_incies = cur_to_update_parent_incies[valid_parent_mask]
            tensor_debug_print(
                "cur_to_update_parent_incies", cur_to_update_parent_incies
            )

            parent_children_hashes = self.voxel_gaussian_array.children_hashes[
                cur_to_update_parent_incies
            ]  # shape [N_parents, 8]

            flat_children_hashes = parent_children_hashes.view(-1)
            tensor_debug_print("flat_children_hashes", flat_children_hashes)

            valid_flat_mask = flat_children_hashes != -1
            tensor_debug_print("valid_flat_mask", valid_flat_mask)

            flat_valid_hashes = flat_children_hashes[valid_flat_mask]
            tensor_debug_print("flat_valid_hashes", flat_valid_hashes)

            if flat_valid_hashes.numel() == 0:
                break  # No children to aggregate

            flat_child_indices = torch.searchsorted(
                self.voxel_gaussian_array.combined_hash, flat_valid_hashes
            )

            child_scalings = torch.exp(self._scaling[flat_child_indices])
            child_features_dc = self._features_dc[flat_child_indices]
            child_features_rest = self._features_rest[flat_child_indices]
            child_opacities = self.get_opacity[flat_child_indices]

            num_parents = cur_to_update_parent_incies.shape[0]
            parent_index_per_child_full = torch.arange(
                num_parents, device=flat_child_indices.device
            ).repeat_interleave(8)
            parent_index_per_child = parent_index_per_child_full[valid_flat_mask]

            # === FIXED TENSOR SHAPES ===
            scaling_sums = torch.zeros(
                (num_parents, self._scaling.shape[1]), device=self._scaling.device
            )

            dc_sums = torch.zeros(
                (num_parents, self._features_dc.shape[1], self._features_dc.shape[2]),
                device=self._features_dc.device,
            )

            rest_sums = torch.zeros(
                (
                    num_parents,
                    self._features_rest.shape[1],
                    self._features_rest.shape[2],
                ),
                device=self._features_rest.device,
            )

            opacities_sums = torch.zeros(
                (num_parents, self._scaling.shape[1]), device=self._scaling.device
            )

            count_children = torch.zeros((num_parents, 1), device=self._scaling.device)

            scaling_sums.index_add_(0, parent_index_per_child, child_scalings)
            dc_sums.index_add_(0, parent_index_per_child, child_features_dc)
            rest_sums.index_add_(0, parent_index_per_child, child_features_rest)
            opacities_sums.index_add_(0, parent_index_per_child, child_opacities)
            count_children.index_add_(
                0,
                parent_index_per_child,
                torch.ones_like(parent_index_per_child, dtype=torch.float32).unsqueeze(
                    1
                ),
            )

            average_children_scaling = scaling_sums / count_children
            average_children_dc = dc_sums / count_children.view(-1, 1, 1)
            average_children_rest = rest_sums / count_children.view(-1, 1, 1)
            average_children_opacities = opacities_sums / count_children

            parent_indices = cur_to_update_parent_incies
            tensor_debug_print("parent_indices", parent_indices)

            self._scaling[parent_indices] = torch.log(
                torch.exp(self._scaling[parent_indices]) / 10
                + average_children_scaling * 9 / 10
            )

            self._features_dc[parent_indices] = (
                self._features_dc[parent_indices] / 10 + average_children_dc * 9 / 10
            )

            self._features_rest[parent_indices] = (
                self._features_rest[parent_indices] / 10
                + average_children_rest * 9 / 10
            )

            # folow reset_opacity
            original_opacities = self.get_opacity.clone()
            original_opacities[parent_indices] = average_children_opacities
            opacities_new = self.inverse_opacity_activation(original_opacities)
            optimizable_tensors = self.replace_tensor_to_optimizer(
                opacities_new, "opacity"
            )
            self._opacity = optimizable_tensors["opacity"]

            cur_update_children_mask = torch.zeros_like(cur_update_children_mask)
            cur_update_children_mask[parent_indices] = True

        logging.debug("---- update_lod_visible_parent_color_and_scale end ----")

    def voxelize_translation_and_scaling(self):
        exp_scaling = torch.exp(self._scaling)
        exp_scaling = exp_scaling.squeeze(1)  # Shape becomes [135041]

        # Use PyTorch for batch processing
        nearest_voxel_levels = self.get_nearest_voxel_level(2 * exp_scaling)

        # Calculate voxel-based scales using tensor operations
        voxel_based_scales = self.get_voxel_sphere_radius(
            nearest_voxel_levels
        )  # Batch processing
        # No need to repeat(1, 3)

        # Calculate voxel-based translations using batch-wise operation
        voxel_based_translation = self.get_nearest_voxel_center(
            nearest_voxel_levels, self._xyz
        )

        # Update the values of _xyz and _scaling in-place without resetting gradients
        self._xyz.data.copy_(voxel_based_translation)
        self._scaling.data.copy_(torch.log(voxel_based_scales))

    def loss_voxelize_translation_and_scaling(self):
        # print
        # self.voxel_gaussian_array.print_size()

        exp_scaling = torch.exp(self._scaling)
        exp_scaling = exp_scaling.squeeze(1)
        # tensor_debug_print("self._scaling", self._scaling)

        # Use PyTorch for batch processing
        nearest_voxel_levels = self.get_nearest_voxel_level(2 * exp_scaling)

        # Get voxel-based scales and translations
        voxel_based_scales = self.get_voxel_sphere_radius(
            nearest_voxel_levels
        )  # Batch processing
        voxel_based_translation = self.get_nearest_voxel_center(
            nearest_voxel_levels, self._xyz
        )
        voxel_lengths = self.get_voxel_length(nearest_voxel_levels)

        # 1) Translation Loss
        # Calculate the distance between the original xyz and nearest voxel center
        translation_diff = self._xyz - voxel_based_translation
        translation_loss = torch.norm(translation_diff, dim=-1) / voxel_lengths

        # 2) Scaling Loss
        # Calculate the difference between the original scaling and the voxel-based scaling (radius)
        scaling_diff = torch.abs(exp_scaling - voxel_based_scales)
        scaling_loss = scaling_diff / voxel_based_scales

        # Average the losses
        loss_voxelize_translation = translation_loss.mean()
        loss_voxelize_scaling = scaling_loss.mean()

        # tensor_debug_print("loss_voxelize_translation", loss_voxelize_translation)
        # tensor_debug_print("loss_voxelize_scaling", loss_voxelize_scaling)

        return loss_voxelize_translation, loss_voxelize_scaling

    def loss_shell_regularizer(self, neighbor_min: int = 5):
        """
        简版‘内部体素’损失：
        - 对每个体素，统计 6 个轴向邻居（同层）的命中数（0..6）
        - 返回 邻居数≥neighbor_min 的体素占比 作为 loss（数值越大越‘实心’）
        约定/依赖：
        - voxel_based_translations : (N,3) float
        - voxel_based_scales       : (N,) 或 (N,3) float（表示半边长 half-size）
        - nearest_voxel_levels     : (N,) int64
        - combined_hash            : (N,) int64（已升序、唯一）
        - hashing: get_relative_position_index_hash / get_root_voxel_index / get_voxel_index_as_hash / get_combined_hash
        """
        translations = self.voxel_gaussian_array.voxel_based_translations
        if translations.numel() == 0:
            return torch.zeros(
                (),
                device=self.voxel_gaussian_array.combined_hash.device,
                dtype=torch.float32,
            )

        device = translations.device
        ftype = translations.dtype
        N = translations.shape[0]
        assert (
            translations.shape[1] == 3
        ), f"translations must be (N,3), got {tuple(translations.shape)}"

        # --- 将 scales 规范为 (N,3)，并注意：scale 为半边长 -> 邻居中心距 = 2 * scale ---
        scales = self.voxel_gaussian_array.voxel_based_scales
        if scales.dim() == 1:
            if scales.shape[0] == N:
                step = scales.view(N, 1).expand(-1, 3)
            elif scales.shape[0] == 1:
                step = scales.view(1, 1).expand(N, 3)
            else:
                raise AssertionError(
                    f"voxel_based_scales length {scales.shape[0]} != N ({N}) and not scalar"
                )
        elif scales.dim() == 2:
            S0, S1 = scales.shape
            assert S0 == N and S1 in (
                1,
                3,
            ), f"voxel_based_scales shape {tuple(scales.shape)} invalid"
            step = scales.expand(-1, 3) if S1 == 1 else scales
        else:
            raise AssertionError(
                f"voxel_based_scales dim must be 1 or 2, got {scales.dim()}"
            )
        neighbor_step = step.to(device=device, dtype=ftype) * 2.0  # 半边长 -> 中心间距
        assert neighbor_step.shape == (N, 3)

        # --- 6 个轴向方向（建议保持 ±1；不要再把这里改成 2）---
        unit_offsets = torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            device=device,
            dtype=ftype,
        )

        keys_sorted = (
            self.voxel_gaussian_array.combined_hash
        )  # (N,) int64, sorted+unique
        levels = self.voxel_gaussian_array.nearest_voxel_levels  # (N,) int64
        assert keys_sorted.dtype == torch.int64 and levels.dtype == torch.int64

        neighbor_hit_count = torch.zeros(N, device=device, dtype=torch.int32)
        direction_hit_count = torch.zeros(6, device=device, dtype=torch.long)

        arange_N = torch.arange(N, device=device, dtype=torch.long)

        # 小工具：安全 membership（避免 OOB）
        def _membership(qhash: torch.Tensor):
            pos = torch.searchsorted(keys_sorted, qhash)
            valid = pos < keys_sorted.numel()
            hit = torch.zeros_like(valid, dtype=torch.bool)
            hit[valid] = keys_sorted[pos[valid]] == qhash[valid]
            return hit, pos

        # 按方向逐次处理（低内存）
        for k in range(6):
            neighbor_positions = translations + neighbor_step * unit_offsets[k].view(
                1, 3
            )  # (N,3)

            rel_hash = self.get_relative_position_index_hash(levels, neighbor_positions)
            root_idx = self.get_root_voxel_index(neighbor_positions)
            root_hash = self.get_voxel_index_as_hash(root_idx)
            nbr_hash = self.get_combined_hash(root_hash, rel_hash)

            hit, pos = _membership(nbr_hash)

            neighbor_hit_count.index_add_(
                0, arange_N, hit.to(neighbor_hit_count.dtype)
            )  # 每命中一次 +1
            direction_hit_count[k] += hit.sum()

        # 直方图（0..6）、内部比例（>=neighbor_min）
        hist = torch.bincount(
            neighbor_hit_count.clamp(min=0, max=6), minlength=7
        )  # (7,)
        internal_mask = neighbor_hit_count >= int(neighbor_min)
        internal_ratio = internal_mask.float().mean()  # 作为 Loss（越大越“实心”）

        # 诊断日志
        enable_print = False
        if enable_print:
            with torch.no_grad():
                dir_rate = (direction_hit_count.float() / float(N)).tolist()
                logging.debug(
                    "[internal_ratio] N=%d | loss=%.6f | dir_hit_rate +x/-x/+y/-y/+z/-z = %s",
                    N,
                    internal_ratio.item(),
                    ", ".join(f"{r:.3f}" for r in dir_rate),
                )
                logging.debug(
                    "[internal_ratio] neighbor_count_hist %s",
                    ", ".join(
                        f"{i}:{int(c)} ({(c.item()/N):.3f})" for i, c in enumerate(hist)
                    ),
                )

        return internal_ratio

    def loss_visible_opacity(self, eps: float = 1e-6) -> torch.Tensor:
        p = self.get_visible_opacity.clamp(eps, 1 - eps)
        return -(p * torch.log(p) + (1 - p) * torch.log1p(-p)).mean()

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        """
        对3D高斯分布进行密集化和修剪的操作

        :param max_grad: 梯度的最大阈值，用于判断是否需要克隆或分割。
        :param min_opacity: 不透明度的最小阈值,低于此值的3D高斯将被删除。
        :param extent: 场景的尺寸范围，用于评估高斯分布的大小是否合适。
        :param max_screen_size: 最大屏幕尺寸阈值，用于修剪过大的高斯分布。
        """

        print("number of gaussians before densify_and_prune: ", self._xyz.shape[0])

        # self.voxel_gaussian_array.save_per_level_plys(self.debug_output_path)
        # self.voxel_gaussian_array.save_lod_visible_per_level_plys(
        #     self.debug_output_path
        # )

        original_voxel_based_translation = (
            self.voxel_gaussian_array.voxel_based_translations
        )
        original_voxel_nearest_level = self.voxel_gaussian_array.nearest_voxel_levels
        original_voxel_length = self.get_voxel_length(original_voxel_nearest_level)
        diff_translation = self._xyz - original_voxel_based_translation
        diff_translation_voxel_length = original_voxel_length / 1
        diff_translation_voxel_length = diff_translation_voxel_length[:, None]
        logging.debug("Still before the densify_and_prune")
        tensor_debug_print("diff_translation", diff_translation)
        tensor_distribution_debug_print("diff_translation", diff_translation)
        tensor_debug_print("diff_translation_voxel_length", diff_translation_voxel_length)
        tensor_distribution_debug_print(
            "diff_translation_voxel_length", diff_translation_voxel_length
        )
        diff_translation_voxel_index = torch.round(
            diff_translation / diff_translation_voxel_length
        ).long()

        # Compute L2 norm for each index
        moved_norms = [
            round(torch.tensor(t, dtype=torch.float32).norm().item(), 2)
            for t in diff_translation_voxel_index.tolist()
        ]

        # Count occurrences by norm and print
        moved_norm_distribution = Counter(moved_norms)
        logging.debug(
            "Distribution of diff_translation_voxel_index norms: "
            + ", ".join(
                f"{norm}: {count}"
                for norm, count in sorted(moved_norm_distribution.items())
            )
        )



        # 计算3D高斯中心的累积梯度并修正NaN值
        grads = self.xyz_gradient_accum / self.denom
        tensor_distribution_debug_print("xyz_gradient_accum", self.xyz_gradient_accum)
        tensor_distribution_debug_print("self.denom", self.denom)
        grads[grads.isnan()] = 0.0

        # Copy the opacity back to the voxel array
        self.voxel_gaussian_array.opacity = self.get_opacity

        # 根据梯度和尺寸阈值进行克隆或分割操作

        logging.debug(f"before get_duplicate_voxel_mask")
        self.get_duplicate_voxel_mask()
        # self.densify_and_clone(grads, max_grad, extent)

        logging.debug(f"after get_duplicate_voxel_mask")
        self.get_duplicate_voxel_mask()

        self.densify_and_split(grads, max_grad, extent)

        self.voxel_gaussian_array.opacity = self.get_opacity

        logging.debug(f"after densify_and_split")
        self.get_duplicate_voxel_mask()

        # 根据梯度和尺寸阈值进行克隆或分割操作
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        logging.debug(f"prune_mask.true: {prune_mask.sum()}")

        # Try delete very small gaussians?
        exp_scaling = torch.exp(self._scaling)
        exp_scaling = exp_scaling.squeeze(1)  # Shape becomes [135041]
        nearest_voxel_levels_without_clamp = self.get_nearest_voxel_level(
            2 * exp_scaling, without_clamp=True
        )
        high_voxel_levels = nearest_voxel_levels_without_clamp > self.max_voxel_level
        prune_mask = torch.logical_or(prune_mask, high_voxel_levels)
        logging.debug(f"prune_mask.true: {prune_mask.sum()}")

        # Try remove duplicate voxels

        # TODO(yu zhang): We shold not see duplicate voxel any more?
        duplicate_voxel_mask = self.get_duplicate_voxel_mask()
        logging.debug(f"duplicate_voxel_mask.true: {duplicate_voxel_mask.sum()}")

        prune_mask = torch.logical_or(prune_mask, duplicate_voxel_mask)

        # try remove the root voxel without children?
        root_voxel_mask = self.voxel_gaussian_array.nearest_voxel_levels == 0
        has_no_children_mask = ~self.voxel_gaussian_array.has_children_per_gaussian()
        root_without_children_mask = torch.logical_and(
            root_voxel_mask, has_no_children_mask
        )
        logging.debug(
            f"root_without_children_mask.true: {root_without_children_mask.sum()}"
        )

        prune_mask = torch.logical_or(prune_mask, root_without_children_mask)
        logging.debug(f"prune_mask.true: {prune_mask.sum()}")

        prune_indices = prune_mask.nonzero(as_tuple=False).squeeze()

        tensor_debug_print("prune_indices", prune_indices)
        tensor_distribution_debug_print("prune_indices", prune_indices)

        # sys.exit("debug print")

        prune_and_dependent_mask = self.get_mask_for_gaussians_descendants(
            self.voxel_gaussian_array, prune_indices
        )
        tensor_debug_print("prune_and_dependent_mask", prune_indices)

        # if max_screen_size:
        #     big_points_vs = self.max_radii2D > max_screen_size
        #     # ???why 0.1 extent
        #     big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
        #     prune_mask = torch.logical_or(
        #         torch.logical_or(prune_mask, big_points_vs), big_points_ws
        #     )

        # TODO(yu zhang): comment this
        self.prune_points(prune_and_dependent_mask)

        # self.voxelize_translation_and_scaling()

        torch.cuda.empty_cache()

        print("number of gaussians after densify_and_prune: ", self._xyz.shape[0])

        self.update_lod_visible_parent_color_and_scale()
        self.voxel_gaussian_array.opacity = self.get_opacity

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        # ??? local gradient may be very large/small, average gradient will more smooth.
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    def add_lod_densification_stats(
        self, lod_viewspace_point_tensor, lod_update_filter
    ):
        visible_indices = torch.where(self.voxel_gaussian_array.lod_visible)[0]
        absolute_indices = visible_indices[
            lod_update_filter
        ]  # Convert to global indices

        # ??? local gradient may be very large/small, average gradient will more smooth.
        self.xyz_gradient_accum[absolute_indices] += torch.norm(
            lod_viewspace_point_tensor.grad[lod_update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[absolute_indices] += 1
        # logging.debug(f"self.voxel_gaussian_array.lod_visible.true: {self.voxel_gaussian_array.lod_visible.sum()}")
        # tensor_debug_print("lod_update_filter", lod_update_filter)
        # tensor_distribution_debug_print("lod_update_filter", lod_update_filter)
        # tensor_distribution_debug_print("xyz_gradient_accum", self.xyz_gradient_accum)
        # tensor_distribution_debug_print("self.denom", self.denom)
