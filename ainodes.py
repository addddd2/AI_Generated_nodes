import torch
import comfy.utils
import math
import torch.nn.functional as F
import random
import cv2
import numpy as np
import json

class ImageScaleToTotalPixelsRound64:
    upscale_methods = ["bilinear", "nearest-exact", "area", "bicubic", "lanczos"]

    @classmethod
    def INPUT_TYPES(s):
        return {"required": { 
            "image": ("IMAGE",), 
            "upscale_method": (s.upscale_methods,),
            "megapixels": ("FLOAT", {"default": 5.63, "min": 0.01, "max": 16.0, "step": 0.01}),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "custom_node_experiments"

    def upscale(self, image, upscale_method, megapixels):
        samples = image.movedim(-1,1)
        total = int(megapixels * 1024 * 1024)

        scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
        width = round(samples.shape[3] * scale_by) // 64 * 64
        height = round(samples.shape[2] * scale_by) // 64 * 64
        
        print("upscale to ", width, height)

        s = comfy.utils.common_upscale(samples, width, height, upscale_method, "disabled")
        s = s.movedim(1,-1)
        return (s,)

class ImageScaleTotalMegapixelsCropRound:
    upscale_methods = ["bilinear", "nearest-exact", "area", "bicubic", "lanczos"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "upscale_method": (s.upscale_methods,),
                "megapixels": ("FLOAT", {"default": 5.63, "min": 0.01, "max": 16.0, "step": 0.01}),
                "multiplier": ("INT", {"default": 32, "min": 8, "max": 64, "step": 8},),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"
    CATEGORY = "custom_node_experiments"

    def upscale(self, image, upscale_method, megapixels, multiplier):
        samples = image.movedim(-1, 1)
        batch, channels, height, width = samples.shape
        total = int(megapixels * 1024 * 1024)

        scale_by = math.sqrt(total / (height * width))
        target_w = round(width * scale_by)
        target_h = round(height * scale_by)

        final_w = (target_w // multiplier) * multiplier
        final_h = (target_h // multiplier) * multiplier

        print(f"Target: {target_w}x{target_h}, Final (rounded): {final_w}x{final_h}, Multiplier: {multiplier}")

        orig_aspect = width / height
        target_aspect = final_w / final_h

        if orig_aspect > target_aspect:
            # Original is wider than target aspect. Crop width.
            new_w = int(height * target_aspect)
            start_x = (width - new_w) // 2
            samples = samples[:, :, :, start_x : start_x + new_w]
        elif orig_aspect < target_aspect:
            # Original is taller than target aspect. Crop height.
            new_h = int(width / target_aspect)
            start_y = (height - new_h) // 2
            samples = samples[:, :, start_y : start_y + new_h, :]

        s = comfy.utils.common_upscale(samples, final_w, final_h, upscale_method, "disabled")
        s = s.movedim(1, -1)
        return (s,)
class ImageBlendLighter:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "blend_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "image3": ("IMAGE",),
                "image4": ("IMAGE",),
                "image5": ("IMAGE",),
                "image6": ("IMAGE",),
                "image7": ("IMAGE",),
                "image8": ("IMAGE",),
                "image9": ("IMAGE",),
            }
        }
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "blend"
    CATEGORY = "custom_node_experiments"

    def blend(self, image1, image2, blend_factor, image3=None, image4=None, image5=None, 
             image6=None, image7=None, image8=None, image9=None):
        # Собираем все непустые изображения в список
        images = [img for img in [image1, image2, image3, image4, image5, 
                                image6, image7, image8, image9] if img is not None]
        
        # Получаем размеры первого изображения как целевые
        batch, target_height, target_width, channels = images[0].shape
        
        # Масштабируем все изображения к размеру первого
        scaled_images = []
        for img in images:
            if img.shape[1:3] != (target_height, target_width):
                # Переставляем размерности для интерполяции [batch, channels, height, width]
                img_channels_first = img.movedim(-1, 1)
                # Масштабируем
                img_resized = F.interpolate(
                    img_channels_first,
                    size=(target_height, target_width),
                    mode='bilinear',
                    align_corners=False
                )
                # Возвращаем размерности в исходный порядок [batch, height, width, channels]
                img = img_resized.movedim(1, -1)
            scaled_images.append(img)
        
        # Применяем метод Lighter последовательно ко всем изображениям
        result = scaled_images[0]
        for img in scaled_images[1:]:
            result = torch.maximum(result, img)
        
        # Применяем коэффициент смешивания
        if blend_factor < 1.0:
            result = image1 * (1 - blend_factor) + result * blend_factor
        
        return (result,)

class ImageOffset:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
            "offset_x": ("INT", {
                "default": 0, 
                "min": -4096,
                "max": 4096,
                "step": 1
            }),
            "offset_y": ("INT", {
                "default": 0,
                "min": -4096,
                "max": 4096,
                "step": 1
            }),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "offset"
    CATEGORY = "custom_node_experiments"

    def offset(self, image, offset_x, offset_y):
        # Получаем размеры изображения [batch, height, width, channels]
        batch, height, width, channels = image.shape
        
        # Создаем новый тензор, заполненный нулями (черный цвет)
        result = torch.zeros_like(image)
        
        # Определяем границы копирования для источника и назначения
        src_start_y = max(0, -offset_y)
        src_end_y = min(height, height - offset_y)
        src_start_x = max(0, -offset_x)
        src_end_x = min(width, width - offset_x)
        
        dst_start_y = max(0, offset_y)
        dst_end_y = min(height, height + offset_y)
        dst_start_x = max(0, offset_x)
        dst_end_x = min(width, width + offset_x)
        
        # Копируем часть изображения с учетом смещения для всего батча
        result[:, dst_start_y:dst_end_y, dst_start_x:dst_end_x, :] = \
            image[:, src_start_y:src_end_y, src_start_x:src_end_x, :]
        
        return (result,)

class RGBtoRYGCBM:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, image):
        # Получаем размеры входного изображения [batch, height, width, channels]
        batch, height, width, channels = image.shape
        
        # Проверяем, что у нас RGB изображение
        if channels != 3:
            raise ValueError("Input image must be RGB (3 channels)")
        
        # Создаем выходной тензор для 6 каналов
        result = torch.zeros((batch, height, width, 6), device=image.device, dtype=image.dtype)
        
        # Получаем RGB каналы
        R = image[..., 0]
        G = image[..., 1]
        B = image[..., 2]
        
        # Вычисляем смешанные цвета
        Y = torch.minimum(R, G)  # Желтый (минимум из R и G)
        C = torch.minimum(G, B)  # Голубой (минимум из G и B)
        M = torch.minimum(R, B)  # Пурпурный (минимум из R и B)
        
        # Усиливаем основные цвета в 2 раза и вычитаем половину смешанных
        R = torch.maximum(R*2 - Y/2 - M/2, torch.zeros_like(R))  # Усиливаем R и убираем половину Y и M
        G = torch.maximum(G*2 - Y/2 - C/2, torch.zeros_like(G))  # Усиливаем G и убираем половину Y и C
        B = torch.maximum(B*2 - C/2 - M/2, torch.zeros_like(B))  # Усиливаем B и убираем половину C и M
        
        # Заполняем каналы RYGCBM
        result[..., 0] = R  # Красный (усиленный)
        result[..., 1] = Y  # Желтый
        result[..., 2] = G  # Зеленый (усиленный)
        result[..., 3] = C  # Голубой
        result[..., 4] = B  # Синий (усиленный)
        result[..., 5] = M  # Пурпурный
        
        return (result,)

class RYGCBMtoRGB:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
            "blend_mode": (["average", "maximum", "minimum"],),
            "normalize": ("BOOLEAN", {"default": True}),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, image, blend_mode, normalize):
        # Получаем размеры входного изображения [batch, height, width, channels]
        batch, height, width, channels = image.shape
        
        # Проверяем, что у нас RYGCBM изображение
        if channels != 6:
            raise ValueError("Input image must be RYGCBM (6 channels)")
        
        # Создаем выходной тензор для RGB
        result = torch.zeros((batch, height, width, 3), device=image.device, dtype=image.dtype)
        
        # Получаем RYGCBM каналы
        R = image[..., 0]  # Красный
        Y = image[..., 1]  # Желтый
        G = image[..., 2]  # Зеленый
        C = image[..., 3]  # Голубой
        B = image[..., 4]  # Синий
        M = image[..., 5]  # Пурпурный
        
        # Вычисляем RGB на основе выбранного метода смешивания
        if blend_mode == "average":
            # R участвует в R, Y, M
            result[..., 0] = (R + Y/2 + M/2) / 2
            # G участвует в Y, G, C
            result[..., 1] = (Y/2 + G + C/2) / 2
            # B участвует в C, B, M
            result[..., 2] = (C/2 + B + M/2) / 2
        elif blend_mode == "maximum":
            # Для каждого канала берем максимум из участвующих цветов
            result[..., 0] = torch.maximum(R, torch.maximum(Y/2, M/2))  # R
            result[..., 1] = torch.maximum(G, torch.maximum(Y/2, C/2))  # G
            result[..., 2] = torch.maximum(B, torch.maximum(C/2, M/2))  # B
        else:  # minimum
            # Для каждого канала берем минимум из участвующих цветов
            result[..., 0] = torch.minimum(R, torch.minimum(Y/2, M/2))  # R
            result[..., 1] = torch.minimum(G, torch.minimum(Y/2, C/2))  # G
            result[..., 2] = torch.minimum(B, torch.minimum(C/2, M/2))  # B
        
        # Нормализация результата
        if normalize:
            # Находим максимальное значение для каждого пикселя по всем каналам
            max_vals = torch.maximum(result[..., 0], 
                                   torch.maximum(result[..., 1], 
                                               result[..., 2]))
            # Избегаем деления на ноль
            max_vals = torch.maximum(max_vals, torch.tensor(1e-8, device=max_vals.device))
            # Нормализуем каждый канал
            result[..., 0] = result[..., 0] / max_vals
            result[..., 1] = result[..., 1] / max_vals
            result[..., 2] = result[..., 2] / max_vals
        
        return (result,)

class ExtractImageChannel:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
            "channel": ("INT", {
                "default": 0,
                "min": 0,
                "max": 64,  # Достаточно большое значение для поддержки разных форматов
                "step": 1
            }),
            "output_mode": (["single_channel", "rgb_repeated"],),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "extract"
    CATEGORY = "custom_node_experiments"

    def extract(self, image, channel, output_mode):
        # Получаем размеры входного изображения [batch, height, width, channels]
        batch, height, width, channels = image.shape
        
        # Проверяем, что запрошенный канал существует
        if channel >= channels:
            raise ValueError(f"Channel {channel} does not exist. Image has {channels} channels.")
        
        # Извлекаем нужный канал
        selected_channel = image[..., channel]
        
        if output_mode == "single_channel":
            # Возвращаем один канал, сохраняя размерность
            return (selected_channel.unsqueeze(-1),)
        else:  # rgb_repeated
            # Создаем RGB изображение, повторяя выбранный канал три раза
            result = torch.zeros((batch, height, width, 3), device=image.device, dtype=image.dtype)
            result[..., 0] = selected_channel  # R
            result[..., 1] = selected_channel  # G
            result[..., 2] = selected_channel  # B
            return (result,)

class MatchRYGCBMColors:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),        # Входное изображение для корректировки
            "reference": ("IMAGE",),     # Образцовое изображение
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "match_colors"
    CATEGORY = "custom_node_experiments"

    def match_colors(self, image, reference):
        # Проверяем, что оба изображения 6-канальные
        if image.shape[-1] != 6 or reference.shape[-1] != 6:
            raise ValueError("Both images must be 6-channel RYGCBM images")
        
        # Вычисляем среднее и стандартное отклонение для каждого канала
        # Используем keepdim=True для сохранения размерности для бродкастинга
        input_mean = torch.mean(image, dim=(1, 2), keepdim=True)
        input_std = torch.std(image, dim=(1, 2), keepdim=True)
        
        ref_mean = torch.mean(reference, dim=(1, 2), keepdim=True)
        ref_std = torch.std(reference, dim=(1, 2), keepdim=True)
        
        # Выводим статистики в консоль
        channels = ['R', 'Y', 'G', 'C', 'B', 'M']
        print("\nInput image statistics:")
        for i, ch in enumerate(channels):
            print(f"{ch}: mean = {input_mean[0,0,0,i]:.4f}, std = {input_std[0,0,0,i]:.4f}")
        
        print("\nReference image statistics:")
        for i, ch in enumerate(channels):
            print(f"{ch}: mean = {ref_mean[0,0,0,i]:.4f}, std = {ref_std[0,0,0,i]:.4f}")
        
        # Избегаем деления на ноль
        eps = 1e-8
        input_std = torch.maximum(input_std, torch.ones_like(input_std) * eps)
        ref_std = torch.maximum(ref_std, torch.ones_like(ref_std) * eps)
        

        # Применяем статистики образца
        matched = (image - input_mean)  * ref_std / input_std + ref_mean
        
        result = matched

        # Ограничиваем значения в диапазоне [0, 1]
        #result = torch.clamp(matched, 0, 1)
        
        # Выводим статистики результата
        result_mean = torch.mean(result, dim=(1, 2), keepdim=True)
        result_std = torch.std(result, dim=(1, 2), keepdim=True)
        
        print("\nResult image statistics:")
        for i, ch in enumerate(channels):
            print(f"{ch}: mean = {result_mean[0,0,0,i]:.4f}, std = {result_std[0,0,0,i]:.4f}")
        
        print("\n" + "-"*50)  # Разделитель для удобства чтения
        
        return (result,)

class TextCommaToWeighted:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "text": ("STRING", {"default": ""}),
            "weight": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 10.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, text, weight):
        if text is None:
            return ("",)
        parts = [p.strip() for p in str(text).split(",")]
        parts = [p for p in parts if p]
        if not parts:
            return ("",)
        formatted = ", ".join([f"({p}:{weight})" for p in parts])
        return (formatted,)

class TextCommaToRandomWeighted:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "text": ("STRING", {"default": ""}),
            "min_weight": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01}),
            "max_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, text, min_weight, max_weight, seed):
        if text is None:
            return ("",)
        random.seed(seed)
        parts = [p.strip() for p in str(text).split(",")]
        parts = [p for p in parts if p]
        if not parts:
            return ("",)
        formatted = ", ".join([f"({p}:{random.uniform(min_weight, max_weight):.2f})" for p in parts])
        return (formatted,)

def rgb_to_xyz(rgb):
    mask = rgb > 0.04045
    rgb[mask] = torch.pow((rgb[mask] + 0.055) / 1.055, 2.4)
    rgb[~mask] = rgb[~mask] / 12.92
    
    # RGB to XYZ matrix multiplication
    xyz_matrix = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], device=rgb.device)
    
    return torch.tensordot(rgb, xyz_matrix.T, dims=([3], [0]))

def xyz_to_lab(xyz):
    # D65 illuminant
    xyz_ref_white = torch.tensor([0.95047, 1.0, 1.08883], device=xyz.device)
    
    # Scale by reference white
    xyz_scaled = xyz / xyz_ref_white
    
    # Nonlinear distortion and linear transformation
    mask = xyz_scaled > 0.008856
    xyz_scaled[mask] = torch.pow(xyz_scaled[mask], 1/3)
    xyz_scaled[~mask] = 7.787 * xyz_scaled[~mask] + 16/116
    
    x, y, z = xyz_scaled.unbind(dim=3)
    
    # Vector operations for L, a, b
    L = (116.0 * y) - 16.0
    a = 500.0 * (x - y)
    b = 200.0 * (y - z)
    
    return torch.stack([L, a, b], dim=3)

def lab_to_xyz(lab):
    L, a, b = lab.unbind(dim=3)
    
    y = (L + 16.0) / 116.0
    x = a / 500.0 + y
    z = y - b / 200.0
    
    xyz = torch.stack([x, y, z], dim=3)
    
    # D65 illuminant
    xyz_ref_white = torch.tensor([0.95047, 1.0, 1.08883], device=lab.device)
    
    mask = xyz > 0.206893
    xyz[mask] = torch.pow(xyz[mask], 3)
    xyz[~mask] = (xyz[~mask] - 16/116) / 7.787
    
    return xyz * xyz_ref_white

def xyz_to_rgb(xyz):
    # XYZ to RGB matrix multiplication
    rgb_matrix = torch.tensor([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252]
    ], device=xyz.device)
    
    rgb = torch.tensordot(xyz, rgb_matrix.T, dims=([3], [0]))
    
    # Inverse companding
    mask = rgb > 0.0031308
    rgb[mask] = 1.055 * torch.pow(rgb[mask], 1/2.4) - 0.055
    rgb[~mask] = 12.92 * rgb[~mask]
    
    return rgb

def rgb_to_lab(rgb):
    xyz = rgb_to_xyz(rgb)
    return xyz_to_lab(xyz)

def lab_to_rgb(lab):
    xyz = lab_to_xyz(lab)
    return xyz_to_rgb(xyz)

class RGBtoLAB:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, image):
        return (rgb_to_lab(image),)

class LABtoRGB:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "convert"
    CATEGORY = "custom_node_experiments"

    def convert(self, image):
        rgb = lab_to_rgb(image)
        return (torch.clamp(rgb, 0, 1),)

class ImageStitcher:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image1": ("IMAGE",),
            "reference": ("IMAGE",),
            "ratio": ("FLOAT", {"default": 0.75, "min": 0.1, "max": 1.0, "step": 0.01}),
            "reproj_thresh": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 20.0, "step": 0.1}),
            "show_matches": ("BOOLEAN", {"default": False}),
        }}
    
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("stitched_image", "matches_visualization")
    FUNCTION = "stitch"
    CATEGORY = "custom_node_experiments"

    def detect_and_describe(self, image):
        """Обнаруживает ключевые точки и извлекает дескрипторы SIFT"""
        # Конвертируем в grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Создаем SIFT детектор
        descriptor = cv2.SIFT_create()
        (kps, features) = descriptor.detectAndCompute(gray, None)
        
        # Конвертируем keypoints в numpy array
        kps = np.float32([kp.pt for kp in kps])
        return (kps, features)

    def match_keypoints(self, kpsA, kpsB, featuresA, featuresB, ratio, reproj_thresh):
        """Сопоставляет ключевые точки между изображениями"""
        # Создаем matcher
        matcher = cv2.DescriptorMatcher_create("BruteForce")
        raw_matches = matcher.knnMatch(featuresA, featuresB, 2)
        
        matches = []
        # Применяем тест Лоу
        for m in raw_matches:
            if len(m) == 2 and m[0].distance < m[1].distance * ratio:
                matches.append((m[0].trainIdx, m[0].queryIdx))
        
        # Вычисляем гомографию если достаточно совпадений
        if len(matches) > 4:
            ptsA = np.float32([kpsA[i] for (_, i) in matches])
            ptsB = np.float32([kpsB[i] for (i, _) in matches])
            (H, status) = cv2.findHomography(ptsA, ptsB, cv2.RANSAC, reproj_thresh)
            return (matches, H, status)
        
        return None

    def draw_matches(self, imageA, imageB, kpsA, kpsB, matches, status):
        """Создает визуализацию совпадений"""
        (hA, wA) = imageA.shape[:2]
        (hB, wB) = imageB.shape[:2]
        
        # Создаем изображение для визуализации
        vis = np.zeros((max(hA, hB), wA + wB, 3), dtype=np.uint8)
        vis[0:hA, 0:wA] = imageA
        vis[0:hB, wA:] = imageB
        
        # Рисуем линии совпадений
        for ((trainIdx, queryIdx), s) in zip(matches, status):
            if s == 1:
                ptA = (int(kpsA[queryIdx][0]), int(kpsA[queryIdx][1]))
                ptB = (int(kpsB[trainIdx][0]) + wA, int(kpsB[trainIdx][1]))
                cv2.line(vis, ptA, ptB, (0, 255, 0), 1)
        
        return vis

    def stitch(self, image1, reference, ratio, reproj_thresh, show_matches):
        """Основная функция совмещения изображений"""

        image2 = reference
        
        # Конвертируем из torch tensor в numpy array
        # image1 и image2 имеют формат [batch, height, width, channels]
        # ComfyUI использует формат [batch, height, width, channels] с значениями [0, 1]
        img1_np = (image1[0].cpu().numpy() * 255).astype(np.uint8)  # Берем первый элемент батча
        img2_np = (image2[0].cpu().numpy() * 255).astype(np.uint8)
        
        # Конвертируем из RGB в BGR для OpenCV
        img1_np = cv2.cvtColor(img1_np, cv2.COLOR_RGB2BGR)
        img2_np = cv2.cvtColor(img2_np, cv2.COLOR_RGB2BGR)
        
        # Обнаруживаем ключевые точки и дескрипторы
        (kps1, features1) = self.detect_and_describe(img1_np)
        (kps2, features2) = self.detect_and_describe(img2_np)
        
        print(f"Обнаружено {len(kps1)} ключевых точек в первом изображении")
        print(f"Обнаружено {len(kps2)} ключевых точек во втором изображении")
        
        # Сопоставляем ключевые точки
        M = self.match_keypoints(kps1, kps2, features1, features2, ratio, reproj_thresh)
        
        if M is None:
            print("Недостаточно совпадений для создания панорамы")
            # Возвращаем первое изображение как fallback
            return (image1, torch.zeros_like(image1))
        
        (matches, H, status) = M
        print(f"Найдено {len(matches)} совпадений")
        
        # Применяем перспективное преобразование
        result = cv2.warpPerspective(img1_np, H, (img1_np.shape[1], img1_np.shape[0]))
        
        # Конвертируем результат обратно из BGR в RGB
        result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        
        # Создаем визуализацию совпадений если нужно
        if show_matches:
            matches_vis = self.draw_matches(img1_np, img2_np, kps1, kps2, matches, status)
            # Конвертируем визуализацию из BGR в RGB
            matches_vis = cv2.cvtColor(matches_vis, cv2.COLOR_BGR2RGB)
            matches_vis_tensor = torch.from_numpy(matches_vis.astype(np.float32) / 255.0).unsqueeze(0)
        else:
            matches_vis_tensor = torch.zeros_like(image1)
        
        # Конвертируем результат обратно в torch tensor в формате ComfyUI
        # [batch, height, width, channels] с значениями [0, 1]
        result_tensor = torch.from_numpy(result.astype(np.float32) / 255.0).unsqueeze(0)
        
        return (result_tensor, matches_vis_tensor)

class ImageMirrorPad:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
            "n": ("INT", {"default": 16, "min": 0, "max": 4096, "step": 1}),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "pad"
    CATEGORY = "custom_node_experiments"

    def pad(self, image, n):
        # image: [batch, height, width, channels], float in [0,1]
        if n == 0:
            return (image,)
        batch, h, w, c = image.shape
        # Эффективный паддинг не может превышать (h-1) и (w-1) для отражения
        n_eff = int(min(n, max(h - 1, 0), max(w - 1, 0)))
        # Если невозможно отразить (очень маленькая картинка), просто вернем исходное
        if n_eff == 0:
            return (image,)

        # Создаем выходной тензор
        out = torch.zeros((batch, h + 2 * n_eff, w + 2 * n_eff, c), device=image.device, dtype=image.dtype)

        # Центр
        out[:, n_eff:n_eff + h, n_eff:n_eff + w, :] = image

        # Левые и правые вертикальные полосы (отражение по X)
        for i in range(n_eff):
            # слева: зеркально отражаем столбцы - берем столбец (i) и копируем его
            out[:, n_eff:n_eff + h, i, :] = image[:, :,n_eff - i, :]
            # справа: зеркально отражаем столбцы - берем столбец (w-1-i) и копируем его
            out[:, n_eff:n_eff + h, n_eff + w + i, :] = image[:, :, w - 1 - i, :]

        # Верхние и нижние горизонтальные полосы (отражение по Y)
        for j in range(n_eff):
            # сверху: зеркально отражаем строки - берем строку (j) и копируем её
            out[:, j, n_eff:n_eff + w, :] = image[:, n_eff - j, :, :]
            # снизу: зеркально отражаем строки - берем строку (h-1-j) и копируем её
            out[:, n_eff + h + j, n_eff:n_eff + w, :] = image[:, h - 1 - j, :, :]

        # Углы: отражение по обоим направлениям
        for j in range(n_eff):
            for i in range(n_eff):
                # верх-лево
                out[:, j, i, :] = image[:, n_eff - j,  n_eff - i, :]
                # верх-право
                out[:, j, n_eff + w + i, :] = image[:, n_eff -j, w - 1 - i, :]
                # низ-лево
                out[:, n_eff + h + j, i, :] = image[:, h - 1 - j, n_eff -i, :]
                # низ-право
                out[:, n_eff + h + j, n_eff + w + i, :] = image[:, h - 1 - j, w - 1 - i, :]

        return (out,)

class ImageCropBorders:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "image": ("IMAGE",),
            "n": ("INT", {"default": 16, "min": 0, "max": 4096, "step": 1}),
        }}
    
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "crop"
    CATEGORY = "custom_node_experiments"

    def crop(self, image, n):
        # image: [batch, height, width, channels]
        if n == 0:
            return (image,)
        batch, h, w, c = image.shape
        top = n
        left = n
        bottom = max(0, h - n)
        right = max(0, w - n)
        if bottom <= top or right <= left:
            # if crop exceeds image, return empty border-cropped to minimal valid
            return (image[:, 0:0, 0:0, :],)
        result = image[:, top:bottom, left:right, :]
        return (result,)
        
class ImageScaleToQwen:
    upscale_methods = [ "bilinear", "nearest-exact", "area", "bicubic", "lanczos"]
    crop_methods = ["disabled", "center"]

    @classmethod
    def INPUT_TYPES(s):
        return {"required": { "image": ("IMAGE",), "upscale_method": (s.upscale_methods,),
                            "total_m": ("INT", {"default": 1024, "min": 16, "max": 40900006}),
                            }}
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "upscale"

    CATEGORY = "custom_node_experiments"

    def upscale(self, image, upscale_method, total_m):
        samples = image.movedim(-1,1)
        total = int(total_m * total_m)
        scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
        width = round(samples.shape[3] * scale_by / 16.0) * 16
        height = round(samples.shape[2] * scale_by / 16.0) * 16
        
        print("upscale to ",width, height)

        s = comfy.utils.common_upscale(samples, width, height, upscale_method, "disabled")
        s = s.movedim(1,-1)
        return (s,)


class RandomDecreasing01Sequence:
    """Текст: случайные числа в [0,1], строго убывающие от 1.0 к 0.0, воспроизводимо по сиду."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "count": ("INT", {"default": 8, "min": 2, "max": 256, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "generate"
    CATEGORY = "custom_node_experiments"

    def generate(self, count, seed):
        rng = random.Random(seed)
        if count < 2:
            count = 2
        if count == 2:
            values = [1.0, 0.0]
        else:
            middle = count - 2
            eps = 1e-12
            # (0,1) со сдвигом от границ, чтобы 1.0 > … > 0.0 строго
            inner = [
                eps + (1.0 - 2.0 * eps) * rng.random() for _ in range(middle)
            ]
            inner.sort(reverse=True)
            values = [1.0] + inner + [0.0]

        text = ", ".join(f"{v:.4f}" for v in values)
        return (text,)


class LTXVLatentTrim:
    """Обрезка латентного видео по slice-синтаксису Python: '2:' — обрезать 2 кадра в начале, ':-2' — с конца."""

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "samples": ("LATENT",),
            "trim": ("STRING", {"default": ":", "multiline": False}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "trim"
    CATEGORY = "custom_node_experiments"

    def _parse_slice(self, text: str, max_len: int) -> tuple:
        """Парсит строку в стиле Python slice ('2:', ':-3', '1:5') и возвращает кортеж (start, end)."""
        text = text.strip()
        if text == ":":
            return (0, max_len)
        parts = text.split(":")
        if len(parts) != 2:
            raise ValueError(f"Неверный формат slice: '{text}'. Ожидался формат вида '2:', ':-3', '1:5'.")
        start_str, end_str = parts
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else max_len
        return (start, end)

    def trim(self, samples, trim):
        latent = samples.copy()
        tensor = samples["samples"]
        num_frames = tensor.shape[2]

        start, end = self._parse_slice(trim, num_frames)

        trimmed = tensor[:, :, start:end, :, :]
        latent["samples"] = trimmed

        return (latent,)


def _ltxv_reshape_to(target_shape: torch.Size, tensor: torch.Tensor) -> torch.Tensor:
    """Переводит тензор латента в форму [batch, C, frames, H, W].

    LTXV латенты могут приходить в разной форме:
    - [C, frames, H, W]  — без batch-дименшн
    - [batch, C, frames, H, W]  — стандартная
    - [batch, frames, C, H, W]  — переставленный channels
    Мы приводим к единому виду, сохраняя batch-размер (dim=0) как у target.
    """
    if tensor.dim() == 4:
        # [C, frames, H, W] -> добавляем batch
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() == 5:
        # Проверяем, не переставлен ли channels (batch, frames, C, H, W)
        # Правильный порядок: [batch, C, frames, H, W], значит tensor.shape[1] > tensor.shape[2]
        # обычно: C=128, frames=число_кадров (маленькое), H=16, W=24
        if tensor.shape[1] < tensor.shape[2]:
            # Возможно порядок [batch, frames, C, H, W] — меняем местами 1 и 2
            tensor = tensor.permute(0, 2, 1, 3, 4)
    return tensor


def _ltxv_concat_latents(latents: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor] | None:
    """Склеивает латенты по оси frames (dim=2)."""
    if len(latents) == 0:
        return None

    output = latents[0].copy()
    tensors = []

    for latent in latents:
        t = latent["samples"]
        tensors.append(t)

    output["samples"] = torch.cat(tensors, dim=2)
    return output


class LTXVLatentConcat:
    """Склеивает два и более латентных видео по оси кадров (frame dimension).

    Поддержка autogrow: добавляй порты через UI-кнопку '+' на нодe
    (samples3, samples4, ...). Максимум 50 портов.
    """

    MAX_INPUTS = 50

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "samples1": ("LATENT",),
                "samples2": ("LATENT",),
            },
            "optional": {
                f"samples{i}": ("LATENT",) for i in range(3, s.MAX_INPUTS + 1)
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "concat"
    CATEGORY = "custom_node_experiments"

    def concat(self, samples1, samples2, samples3=None, samples4=None, samples5=None,
               samples6=None, samples7=None, samples8=None, samples9=None, samples10=None,
               samples11=None, samples12=None, samples13=None, samples14=None, samples15=None,
               samples16=None, samples17=None, samples18=None, samples19=None, samples20=None,
               samples21=None, samples22=None, samples23=None, samples24=None, samples25=None,
               samples26=None, samples27=None, samples28=None, samples29=None, samples30=None,
               samples31=None, samples32=None, samples33=None, samples34=None, samples35=None,
               samples36=None, samples37=None, samples38=None, samples39=None, samples40=None,
               samples41=None, samples42=None, samples43=None, samples44=None, samples45=None,
               samples46=None, samples47=None, samples48=None, samples49=None, samples50=None,
               **kwargs):
        latents = []
        for i in range(1, self.MAX_INPUTS + 1):
            lat = locals().get(f"samples{i}")
            if lat is not None:
                latents.append(lat)
            else:
                break

        return (_ltxv_concat_latents(latents),)



class PiDLatentTileSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_image": ("LATENT",),
                # Коэффициент апскейла пикселей после декодирования. 
                # Если латент 64x64 (512px) и апскейл 4x, итог 2048px. VAE scale = 8. Итого 8 * 4 = 32.
                "upscale_factor": ("INT", {"default": 4, "min": 1, "max": 8, "step": 1}),
                "vae_type": (["flux1", "flux2","qwen"],),
            }
        }
    
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent_tiles", "offsets_json")
    FUNCTION = "split"
    CATEGORY = "PiD/Tiling"

    def split(self, latent_image, upscale_factor, vae_type):
        samples = latent_image["samples"]
        if vae_type == "qwen":
            B, C, _, H, W = samples.shape
        else:
            B, C, H, W = samples.shape
        
        if vae_type == "flux1":
            vae_step = 8
            step_over = 56
        elif vae_type == "flux2":
            vae_step = 16
            step_over = 28
        else:
            vae_step = 8
            step_over = 56
        
        chunk_size = 512 // vae_step # 512px / 8 = 64 (размер куска в латентном пространстве)
        orig_H, orig_W = H, W
        
        # Если исходник меньше 64x64, делаем reflect padding, чтобы избежать ошибок срезов
        if vae_type == "qwen":
            if H < chunk_size:
                samples = F.pad(samples, (0, 0, 0, 0, chunk_size - H), mode='reflect')
                H = chunk_size
            if W < chunk_size:
                samples = F.pad(samples, (0, chunk_size - W, 0, 0, 0), mode='reflect')
                W = chunk_size
        else:
            if H < chunk_size:
                samples = F.pad(samples, (0, 0, 0, chunk_size - H), mode='reflect')
                H = chunk_size
            if W < chunk_size:
                samples = F.pad(samples, (0, chunk_size - W, 0, 0), mode='reflect')
                W = chunk_size
            
        # Вычисление количества тайлов и шага (автоматический расчет нахлеста)
        # Мы гарантируем шаг >= 32 (то есть нахлест <= 50%), чтобы маски не перекрывали сами себя
        if H > chunk_size:
            N_h = math.ceil((H - chunk_size) / step_over) + 1
            step_h = (H - chunk_size) / (N_h - 1)
        else:
            N_h = 1
            step_h = 0
            
        if W > chunk_size:
            N_w = math.ceil((W - chunk_size) / step_over) + 1
            step_w = (W - chunk_size) / (N_w - 1)
        else:
            N_w = 1
            step_w = 0
            
        tiles = []
        for i in range(N_h):
            for j in range(N_w):
                y = int(round(i * step_h))
                x = int(round(j * step_w))
                
                # Защита от выхода за границы
                if y + chunk_size > H: y = H - chunk_size
                if x + chunk_size > W: x = W - chunk_size
                    
                tiles.append((y, x))
                
        # Нарезка латентов
        latent_tiles = []
        
        if vae_type == "qwen":
            for y, x in tiles:
                tile = samples[:, :, :, y:y+chunk_size, x:x+chunk_size]
                latent_tiles.append(tile)
        else:
            for y, x in tiles:
                tile = samples[:, :, y:y+chunk_size, x:x+chunk_size]
                latent_tiles.append(tile)
            
        # Объединяем все куски в один большой батч
        latent_tiles_tensor = torch.cat(latent_tiles, dim=0)
        
        # Вычисление нахлеста для маски склейки
        overlap_y_latent = chunk_size - step_h if N_h > 1 else 0
        overlap_x_latent = chunk_size - step_w if N_w > 1 else 0
        
        pixel_scale = vae_step * upscale_factor # 8 (VAE) * upscale_factor
        overlap_y_px = int(round(overlap_y_latent * pixel_scale))
        overlap_x_px = int(round(overlap_x_latent * pixel_scale))
        
        # Формирование JSON со смещениями в пиксельном пространстве апскейлнутого изображения
        offsets = []
        for y, x in tiles:
            offsets.append({
                "y": int(y * pixel_scale),
                "x": int(x * pixel_scale)
            })
            
        json_data = {
            "tiles": offsets,
            "overlap_y": overlap_y_px,
            "overlap_x": overlap_x_px,
            "chunk_size_px": chunk_size * pixel_scale, # Должно быть 2048
            "image_size_px": {"h": orig_H * pixel_scale, "w": orig_W * pixel_scale}
        }
        
        return ({"samples": latent_tiles_tensor}, json.dumps(json_data))


class PiDImagesTileMerge:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",), # Ожидается батч [N, H, W, C]
                "offsets_json": ("STRING", {"multiline": False, "forceInput": True}),
            }
        }
        
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("merged_image",)
    FUNCTION = "merge"
    CATEGORY = "PiD/Tiling"

    def merge(self, images, offsets_json):
        N, H, W, C = images.shape
        
        data = json.loads(offsets_json)
        offsets = data["tiles"]
        overlap_y = data["overlap_y"]
        overlap_x = data["overlap_x"]
        out_H = data["image_size_px"]["h"]
        out_W = data["image_size_px"]["w"]
        
        num_tiles = len(offsets)
        if N % num_tiles != 0:
            raise ValueError(f"Ошибка батча: получено {N} картинок, но тайлов {num_tiles}. Убедитесь, что склеивается один полный набор.")
            
        B = N // num_tiles
        images = images.view(B, num_tiles, H, W, C)
        
        # Генерация 1D линейных масок для плавного затухания
        def get_mask(size, blend_size):
            mask = torch.ones(size, dtype=images.dtype, device=images.device)
            if blend_size > 0:
                bs = min(blend_size, size)
                ramp = torch.linspace(0, 1, bs, dtype=images.dtype, device=images.device)
                mask[:bs] = ramp
                mask[-bs:] = ramp.flip(0)
            return mask

        mask_y = get_mask(H, overlap_y)
        mask_x = get_mask(W, overlap_x)
        
        # Создание 2D маски
        mask_2d = mask_y.unsqueeze(1) * mask_x.unsqueeze(0)
        mask_2d = mask_2d.unsqueeze(-1) # [H, W, 1] для broadcasting с картинкой
        
        out_images = []
        for b in range(B):
            out_image = torch.zeros((out_H, out_W, C), dtype=images.dtype, device=images.device)
            out_weights = torch.zeros((out_H, out_W), dtype=images.dtype, device=images.device)
            
            for i, offset in enumerate(offsets):
                y = offset["y"]
                x = offset["x"]
                
                img = images[b, i]
                
                # Накладываем с учетом весов маски
                out_image[y:y+H, x:x+W] += img * mask_2d
                out_weights[y:y+H, x:x+W] += mask_2d.squeeze(-1)
                
            # Избегаем деления на ноль и нормализуем яркость
            out_weights = torch.clamp(out_weights, min=1e-6)
            out_image = out_image / out_weights.unsqueeze(-1)
            out_images.append(out_image)
            
        out_images = torch.stack(out_images)
        return (out_images,)
        

class LatentBatchToLatentList:
    """
    Разбивает один батч латентных изображений на список отдельных LATENT объектов.
    Полезно, когда нужно применить разные промпты/параметры к каждому элементу батча.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latents": ("LATENT",),
            }
        }

    RETURN_TYPES = ("LATENT",)
    OUTPUT_IS_LIST = (True,)  # Говорим ComfyUI, что возвращаем массив латентов
    FUNCTION = "split"
    CATEGORY = "PiD/Utils"

    def split(self, latents):
        samples = latents["samples"]
        B = samples.shape[0]
        
        result = []
        for i in range(B):
            # Создаём новый объект LATENT с батч-сайзом 1
            item = {"samples": samples[i:i+1].clone()}
            
            # Если есть noise_mask — тоже разбиваем его
            if "noise_mask" in latents and latents["noise_mask"] is not None:
                item["noise_mask"] = latents["noise_mask"][i:i+1].clone()
                
            result.append(item)
            
        return (result,)


class LatentListToLatentBatch:
    """
    Обратная нода: склеивает список отдельных LATENT обратно в один батч.
    Принимает несколько латентов (через '+'-кнопку ComfyUI) и объединяет их.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latents": ("LATENT",),  # ComfyUI автоматически соберёт их в список
            }
        }

    RETURN_TYPES = ("LATENT",)
    INPUT_IS_LIST = True  # Принимаем список входов
    FUNCTION = "merge"
    CATEGORY = "PiD/Utils"

    def merge(self, latents):
        # latents — это список (или кортеж) из нескольких LATENT объектов
        samples_list = []
        masks_list = []
        has_masks = False
        
        for lt in latents:
            samples_list.append(lt["samples"])
            if "noise_mask" in lt and lt["noise_mask"] is not None:
                masks_list.append(lt["noise_mask"])
                has_masks = True
            else:
                masks_list.append(None)
                
        # Проверяем, что все латенты имеют одинаковый spatial размер
        base_shape = samples_list[0].shape
        for s in samples_list[1:]:
            if s.shape[1:] != base_shape[1:]:
                raise ValueError(
                    f"Все латенты должны иметь одинаковый размер (C, H, W). "
                    f"Получено: {base_shape[1:]} и {s.shape[1:]}"
                )
                
        # Склейка в один батч
        merged_samples = torch.cat(samples_list, dim=0)
        
        result = {"samples": merged_samples}
        
        if has_masks:
            # Если хотя бы у одного есть маска — склеиваем все, недостающие дополняем нулями
            full_masks = []
            for m, s in zip(masks_list, samples_list):
                if m is not None:
                    full_masks.append(m)
                else:
                    # Создаём маску того же spatial размера, что и латент
                    dummy_mask = torch.zeros(
                        (s.shape[0], s.shape[2], s.shape[3]),
                        dtype=s.dtype,
                        device=s.device
                    )
                    full_masks.append(dummy_mask)
            result["noise_mask"] = torch.cat(full_masks, dim=0)
            
        return (result,)


import re
import torch


class LatentPermute:
    """
    Меняет порядок измерений у LATENT["samples"] с помощью torch.permute.

    Порядок задаётся строкой, например:
        0,2,3,1
        b,h,w,c
        reverse
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),

                "dims": ("STRING", {
                    "multiline": True,
                    "default": "0,1,2,3",
                    "tooltip": (
                        "Аргументы для torch.permute. "
                        "Примеры: 0,2,3,1 | b,h,w,c | reverse"
                    ),
                }),

                "contiguous": ("BOOLEAN", {
                    "default": True,
                    "tooltip": (
                        "Сделать тензор непрерывным в памяти после permute. "
                        "Обычно лучше оставить включённым."
                    ),
                }),
            },

            "optional": {
                "permute_noise_mask": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Если в LATENT есть noise_mask и у него такое же число измерений, "
                        "применить к нему тот же самый permute."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)

    FUNCTION = "permute"
    CATEGORY = "latent/advanced"
    OUTPUT_NODE = False

    DESCRIPTION = "Переставляет измерения у latent-тензора через torch.permute."

    # Слова, которые можно игнорировать, если пользователь написал что-то вроде:
    # torch.permute(0, 2, 3, 1)
    _IGNORED_WORDS = {
        "permute",
        "torch",
        "latent",
        "samples",
        "dims",
        "dimension",
        "dimensions",
        "args",
        "arguments",
        "order",
    }

    @staticmethod
    def _resolve_name(name: str, ndim: int) -> int:
        """
        Преобразует символьные обозначения измерений в индексы.

        Поддерживаются удобные варианты:
            4D latent: b,c,h,w
            5D latent: b,c,d,h,w
        """

        name = name.lower()

        aliases = {
            # Например, для тензора вида [C, H, W]
            3: {
                "b": 0, "batch": 0, "n": 0,
                "c": 0, "channel": 0, "channels": 0,
                "h": 1, "height": 1, "y": 1,
                "w": 2, "width": 2, "x": 2,
            },

            # Обычный ComfyUI latent: [B, C, H, W]
            4: {
                "b": 0, "batch": 0, "n": 0,
                "c": 1, "channel": 1, "channels": 1,
                "h": 2, "height": 2, "y": 2,
                "w": 3, "width": 3, "x": 3,
            },

            # Например, видео/объёмный latent: [B, C, D, H, W]
            5: {
                "b": 0, "batch": 0, "n": 0,
                "c": 1, "channel": 1, "channels": 1,
                "d": 2, "depth": 2, "z": 2,
                "h": 3, "height": 3, "y": 3,
                "w": 4, "width": 4, "x": 4,
            },
        }

        if ndim in aliases and name in aliases[ndim]:
            return aliases[ndim][name]

        # Запасной вариант для нестандартных размерностей.
        if name in {"b", "batch", "n"}:
            return 0

        if name in {"c", "channel", "channels"}:
            return 1 if ndim >= 4 else 0

        if name in {"d", "depth", "z"} and ndim >= 3:
            return 2

        if name in {"h", "height", "y"} and ndim >= 2:
            return ndim - 2

        if name in {"w", "width", "x"} and ndim >= 1:
            return ndim - 1

        raise ValueError(
            f"Не удалось распознать измерение {name!r} для тензора с {ndim} измерениями. "
            "Используй числовые индексы, например: 0,2,3,1."
        )

    @classmethod
    def _parse_dims(cls, text, ndim: int):
        """
        Парсит строку в tuple измерений для torch.permute.

        Поддерживаются примеры:
            "0,1,2,3"
            "[0, 2, 3, 1]"
            "b,h,w,c"
            "permute(0,2,3,1)"
            "reverse"
            "-1,-2,-3,-4"
        """

        if text is None:
            raise ValueError("Поле dims не может быть пустым.")

        s = str(text).strip()
        if not s:
            raise ValueError("Поле dims не может быть пустым.")

        # Поддержка вариантов вроде:
        # dims=0,1,2,3
        if "=" in s:
            s = s.split("=", 1)[1]

        # Поддержка вариантов вроде:
        # permute(0, 2, 3, 1)
        m = re.search(r"\((.*)\)", s, flags=re.S)
        if m:
            s = m.group(1)

        # Можно писать комментарии после #:
        # 0,2,3,1  # channels last
        if "#" in s:
            s = s.split("#", 1)[0]

        # Убираем лишние символы по краям.
        s = s.strip(" \t\r\n\"'`[](){}<>")

        low = s.strip().lower()

        # Специальные короткие режимы.
        if low in {"reverse", "reversed", "invert", "inverted"}:
            return tuple(reversed(range(ndim)))

        if low in {"identity", "same", "original", "none"}:
            return tuple(range(ndim))

        # Достаём числа и слова.
        # Например из "0, 2, 3, 1" получится ["0", "2", "3", "1"].
        # Из "b,h,w,c" получится ["b", "h", "w", "c"].
        tokens = re.findall(r"[+-]?\d+|[A-Za-z_][A-Za-z0-9_]*", s)

        parts = []
        for tok in tokens:
            if tok.lower() in cls._IGNORED_WORDS:
                continue
            parts.append(tok)

        if not parts:
            raise ValueError(
                f"Не удалось найти порядок измерений в строке: {text!r}. "
                "Пример: 0,2,3,1"
            )

        dims = []

        for p in parts:
            if re.fullmatch(r"[+-]?\d+", p):
                d = int(p)
            else:
                d = cls._resolve_name(p, ndim)

            # Поддержка отрицательных индексов.
            if d < 0:
                d += ndim

            if d < 0 or d >= ndim:
                raise ValueError(
                    f"Измерение {p!r} после нормализации равно {d}, "
                    f"но допустимый диапазон для тензора с {ndim} измерениями: "
                    f"0..{ndim - 1}."
                )

            dims.append(d)

        if len(dims) != ndim:
            raise ValueError(
                f"Для torch.permute нужно указать ровно {ndim} измерений, "
                f"а распознано {len(dims)}: {dims}. "
                f"Исходная строка: {text!r}."
            )

        if len(set(dims)) != len(dims):
            raise ValueError(
                f"Измерения в permute должны быть уникальными. Получено: {dims}."
            )

        return tuple(dims)

    def permute(self, latent, dims, contiguous=True, permute_noise_mask=False):
        if not isinstance(latent, dict):
            raise ValueError("Ожидался LATENT в виде словаря.")

        if "samples" not in latent or not torch.is_tensor(latent["samples"]):
            raise ValueError("В LATENT отсутствует ключ 'samples' с тензором.")

        samples = latent["samples"]

        perm = self._parse_dims(dims, samples.ndim)

        # Копируем словарь, чтобы не менять входной объект напрямую.
        out = dict(latent)

        out["samples"] = samples.permute(*perm)

        if contiguous:
            out["samples"] = out["samples"].contiguous()

        if permute_noise_mask and "noise_mask" in out:
            mask = out["noise_mask"]

            if torch.is_tensor(mask):
                if mask.ndim != samples.ndim:
                    raise ValueError(
                        f"noise_mask имеет {mask.ndim} измерений, "
                        f"а samples имеет {samples.ndim} измерений. "
                        "Нельзя применить один и тот же permute."
                    )

                out["noise_mask"] = mask.permute(*perm)

                if contiguous:
                    out["noise_mask"] = out["noise_mask"].contiguous()

        return (out,)

class LatentConcatDim:
    """
    Склеивает два LATENT по выбранному измерению.

    Например, для 5D-латента [B, C, T, H, W]:
    dim=2 склеит по T/frames.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_a": ("LATENT",),
                "latent_b": ("LATENT",),
                "dim": ("INT", {
                    "default": 2,
                    "min": 0,
                    "max": 5,
                    "step": 1,
                    "tooltip": "Измерение, по которому склеивать тензоры."
                }),
                "contiguous": ("BOOLEAN", {
                    "default": True,
                }),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "concat"
    CATEGORY = "latent/advanced"
    OUTPUT_NODE = False

    def concat(self, latent_a, latent_b, dim, contiguous=True):
        if not isinstance(latent_a, dict) or "samples" not in latent_a:
            raise ValueError("latent_a не содержит samples")

        if not isinstance(latent_b, dict) or "samples" not in latent_b:
            raise ValueError("latent_b не содержит samples")

        a = latent_a["samples"]
        b = latent_b["samples"]

        if a.ndim != b.ndim:
            raise ValueError(
                f"У латентов разное число измерений: {a.ndim} и {b.ndim}."
            )

        ndim = a.ndim

        if dim < 0:
            dim += ndim

        if dim < 0 or dim >= ndim:
            raise ValueError(
                f"dim={dim} вне диапазона для {ndim} измерений."
            )

        # Все измерения, кроме склеиваемого, должны совпадать.
        for i, (sa, sb) in enumerate(zip(a.shape, b.shape)):
            if i == dim:
                continue
            if sa != sb:
                raise ValueError(
                    f"Нельзя склеить латенты: измерение {i} отличается: {sa} != {sb}. "
                    f"Полные формы: {tuple(a.shape)} и {tuple(b.shape)}."
                )

        out = dict(latent_a)
        out["samples"] = torch.cat([a, b], dim=dim)

        if contiguous:
            out["samples"] = out["samples"].contiguous()

        print(f"[LatentConcatDim] dim={dim}, output shape: {tuple(out['samples'].shape)}")

        return (out,)

import torch
import numpy as np

class RadialGradientMaskNode:
    """
    Создает маску с радиальным градиентом для удаления виньетирования.
    
    Параметры:
        width: Ширина выходной маски (int).
        height: Высота выходной маски (int).
        start_ratio: Доля от половины диагонали, где начинается градиент (0.0 = центр, 1.0 = угол). 
                     Значения < 0 будут обрезаны до 0.
        end_ratio: Доля от half-diagonal, где заканчивается градиент (полная непрозрачность/единица).
                   Если end_ratio <= start_ratio, то будет создан резкий переход или сплошная маска.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "height": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "start_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.01}),
                "end_ratio": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "create_mask"
    CATEGORY = "image/mask"
    TITLE = "Radial Gradient Mask"

    def create_mask(self, width, height, start_ratio, end_ratio):
        # Определяем устройство (GPU если доступно, иначе CPU)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Создаем координатную сетку
        y_coords = torch.linspace(-1, 1, steps=height, device=device)
        x_coords = torch.linspace(-1, 1, steps=width, device=device)
        
        # Meshgrid: shape [H, W]
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Вычисляем расстояние от центра (0,0) в нормализованных координатах [-1, 1]
        dist = torch.sqrt(xx**2 + yy**2)
        
        # Нормализация расстояния относительно половины диагонали единичного квадрата?
        # Нет, мы хотим привязать к реальной геометрии изображения.
        # Максимальное возможное расстояние от центра до угла при normalization -1..1 равно sqrt(2) ~ 1.414
        # Но пользователь хочет доли от ДИАГОНАЛИ ИЗОБРАЖЕНИЯ.
        
        # Пересчитаем логику:
        # Диагональ D = sqrt(W^2 + H^2)
        # Половина диагоны Half_D = D / 2
        # Расстояние от центра до пикселя (x,y) в пикселях:
        # px_dist = sqrt((x_center - x)^2 + (y_center - y)^2)
        
        # Более простой подход через нормализацию координат:
        # Пусть u = x/W, v = y/H -> диапазон [0,1]. Центр (0.5, 0.5).
        # Или используем центрированные координаты в пикселях:
        cx = width / 2.0
        cy = height / 2.0
        
        # Координаты в пикселях
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=device),
            torch.arange(width, dtype=torch.float32, device=device),
            indexing='ij'
        )
        
        # Расстояние от центра в пикселях
        pixel_dist = torch.sqrt((grid_x - cx)**2 + (grid_y - cy)**2)
        
        # Длина половины диагонали в пикселях
        half_diagonal = torch.tensor(np.sqrt(cx**2 + cy**2), dtype=torch.float32, device=device)
        
        # Нормализированное расстояние: 0 в центре, 1 в углу (если бы это был квадрат)
        # Для прямоугольника: значение > 1 возможно за пределами углов? 
        # Нет, максимальное расстояние от центра до любой точки внутри прямоугольника 
        # находится именно в углу и равно half_diagonal.
        # Следовательно, normalized_dist будет в диапазоне [0, 1] для всех точек внутри изображения.
        
        normalized_dist = pixel_dist / half_diagonal
        
        # Применяем линейную интерполяцию между start_ratio и end_ratio
        # Формула: value = clamp((dist - start) / (end - start), 0, 1)
        
        diff = end_ratio - start_ratio
        
        if abs(diff) < 1e-6:
            # Избегаем деления на ноль. Если старт == финиш, делаем жесткий порог
            mask = (normalized_dist >= start_ratio).to(torch.float32)
        else:
            linear_val = (normalized_dist - start_ratio) / diff
            mask = torch.clamp(linear_val, min=0.0, max=1.0)
            
        # Добавляем размер батча (ComfyUI ожидает MASK как [B, H, W])
        mask = mask.unsqueeze(0)
        
        return (mask,)
        
import torch

try:
    from comfy.utils import common_upscale  # родной ресайз ComfyUI (lanczos)
except Exception:
    common_upscale = None


def _resize(img: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """[H, W, C] -> [height, width, C]"""
    h, w = img.shape[0], img.shape[1]
    if (w, h) == (width, height):
        return img
    x = img.movedim(-1, 0).unsqueeze(0)  # [1, C, H, W]
    if common_upscale is not None:
        x = common_upscale(x, width, height, "lanczos", "disabled")
    else:  # fallback, если comfy.utils недоступен
        x = torch.nn.functional.interpolate(
            x, size=(height, width), mode="bicubic", antialias=True
        )
    return x[0].movedim(0, -1)


def _match_channels(a: torch.Tensor, b: torch.Tensor):
    """Приводит оба кадра к одному числу каналов (gray / RGB / RGBA)."""
    if a.shape[-1] == b.shape[-1]:
        return a, b
    target = max(a.shape[-1], b.shape[-1])

    def fix(t):
        c = t.shape[-1]
        if c == 1 and target >= 3:
            t, c = t.repeat(1, 1, 3), 3
        if c == 3 and target == 4:
            alpha = torch.ones(*t.shape[:-1], 1, dtype=t.dtype, device=t.device)
            t, c = torch.cat((t, alpha), dim=-1), 4
        if c < target:
            pad = torch.zeros(*t.shape[:-1], target - c, dtype=t.dtype, device=t.device)
            t = torch.cat((t, pad), dim=-1)
        return t[..., :target]

    return fix(a), fix(b)


def _gap(height, width, channels, color, ref):
    value = {"black": 0.0, "white": 1.0, "gray": 0.5}[color]
    g = torch.full((height, width, channels), value, dtype=ref.dtype, device=ref.device)
    if channels == 4:
        g[..., 3] = 1.0
    return g


class ImageJoin:
    """Склейка двух изображений: слева направо или сверху вниз."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image1": ("IMAGE",),
                "image2": ("IMAGE",),
                "direction": (["horizontal", "vertical"], {"default": "horizontal"}),
                "match_size": (["larger", "smaller"], {"default": "larger"}),
            },
            "optional": {
                "gap": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "gap_color": (["black", "white", "gray"], {"default": "black"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "join"
    CATEGORY = "image"

    def join(self, image1, image2, direction, match_size, gap=0, gap_color="black"):
        n = max(image1.shape[0], image2.shape[0])
        results = []

        for i in range(n):
            # попарная склейка батчей; короткий батч переиспользует последний кадр
            a = image1[min(i, image1.shape[0] - 1)]
            b = image2[min(i, image2.shape[0] - 1)]
            a, b = _match_channels(a, b)

            h1, w1 = a.shape[0], a.shape[1]
            h2, w2 = b.shape[0], b.shape[1]
            c = a.shape[-1]

            if direction == "horizontal":
                # выравниваем по высоте, ширины пересчитываем пропорционально
                t = max(h1, h2) if match_size == "larger" else min(h1, h2)
                a = _resize(a, max(1, round(w1 * t / h1)), t)
                b = _resize(b, max(1, round(w2 * t / h2)), t)
                parts = [a, b]
                if gap > 0:
                    parts.insert(1, _gap(t, gap, c, gap_color, a))
                out = torch.cat(parts, dim=1)  # склейка по ширине
            else:
                # выравниваем по ширине, высоты пересчитываем пропорционально
                t = max(w1, w2) if match_size == "larger" else min(w1, w2)
                a = _resize(a, t, max(1, round(h1 * t / w1)))
                b = _resize(b, t, max(1, round(h2 * t / w2)))
                parts = [a, b]
                if gap > 0:
                    parts.insert(1, _gap(gap, t, c, gap_color, a))
                out = torch.cat(parts, dim=0)  # склейка по высоте

            results.append(out.clamp(0.0, 1.0))

        if all(r.shape == results[0].shape for r in results):
            return (torch.stack(results, dim=0),)
        print("[ImageJoin] Размеры результатов в батче различаются, возвращаю первый кадр.")
        return (results[0].unsqueeze(0),)
        
        

class ImageBrightnessMultiplier:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "factor": ("FLOAT", {
                    "default": 0.95, 
                    "min": 0.0001, 
                    "max": 100.0, 
                    "step": 0.01,
                    "round": False
                }),
                "mode": (["multiply", "divide"], {"default": "multiply"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "image/adjustments"

    def process(self, image, factor, mode):
        if mode == "multiply":
            result = image * factor
        else:
            result = image / factor
            
        return (result,)


# -*- coding: utf-8 -*-
"""
Prompt from Image Metadata — извлечение промпта из метаданных изображения.

PNG: tEXt / zTXt / iTXt chunks "prompt" и "workflow" (как читает сам ComfyUI),
JPG/WEBP: fallback через EXIF (Prompt:/Workflow:/UserComment), A1111 parameters.
Текст ищется в узлах easy showAnything / CLIPTextEncode (список типов настраивается),
с обходом связей, если текст приходит из другого узла.
"""

import hashlib
import json
import os
import struct
import zlib

import folder_paths

try:
    from PIL import Image
except Exception:
    Image = None
    
import numpy as np
import torch
from PIL import ImageOps, ImageSequence

try:
    import node_helpers
    _pillow = node_helpers.pillow          # ретраи для битых/недописанных файлов
except Exception:
    _pillow = lambda fn, *a, **kw: fn(*a, **kw)
    

PNG_SIG = b"\x89PNG\r\n\x1a\n"
DEFAULT_TYPES = ["easy showAnything", "CLIPTextEncode"]
TEXT_KEYS = ("text", "prompt", "string", "caption", "value",
             "positive", "negative", "populated_text", "wildcard_text")


# ---------------------------------------------------------------- helpers
def _decode(b):
    for enc in ("utf-8", "latin-1"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", "replace")


def _flatten(v, out=None):
    """Собирает все строки из str / list / dict (виджеты бывают вложенными)."""
    if out is None:
        out = []
    if isinstance(v, str):
        if v.strip():
            out.append(v)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _flatten(x, out)
    elif isinstance(v, dict):
        for x in v.values():
            _flatten(x, out)
    return out


def _is_link(v):
    """API-связь: [node_id, slot]."""
    return (isinstance(v, (list, tuple)) and len(v) == 2
            and isinstance(v[0], (str, int)) and isinstance(v[1], int)
            and not isinstance(v[1], bool))


def _json_or_none(s):
    if isinstance(s, (dict, list)):
        return s
    if not isinstance(s, str):
        return None
    s = s.strip()
    if not s or s[0] not in "{[":
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _id_key(nid):
    try:
        return (0, int(nid), "")
    except Exception:
        return (1, 0, str(nid))


# ---------------------------------------------------------------- metadata
def _png_chunks(data):
    """Ручной разбор чанков PNG (аналог pnginfo во фронтенде ComfyUI)."""
    info = {}
    pos, n = 8, len(data)
    while pos + 8 <= n:
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        if length > n - pos - 12:
            break
        body = data[pos + 8:pos + 8 + length]
        try:
            if ctype == b"tEXt":
                k, _, v = body.partition(b"\x00")
                info[_decode(k)] = _decode(v)
            elif ctype == b"zTXt":
                k, _, rest = body.partition(b"\x00")
                if rest:
                    info[_decode(k)] = _decode(zlib.decompress(rest[1:]))
            elif ctype == b"iTXt":
                k, _, rest = body.partition(b"\x00")
                if len(rest) >= 2:
                    cflag = rest[0]
                    rest = rest[2:]
                    _lang, _, rest = rest.partition(b"\x00")
                    _tr, _, txt = rest.partition(b"\x00")
                    if cflag == 1:
                        txt = zlib.decompress(txt)
                    info[_decode(k)] = _decode(txt)
        except Exception:
            pass
        pos += 12 + length
    return info


def _pil_info(path):
    """Fallback: PIL info + EXIF (jpg/webp/png eXIf)."""
    out = {}
    if Image is None:
        return out
    try:
        with Image.open(path) as im:
            for k, v in (im.info or {}).items():
                if isinstance(v, bytes):
                    v = _decode(v)
                if isinstance(v, str):
                    out.setdefault(str(k), v)
            try:
                exif = im.getexif()
            except Exception:
                exif = None
            if exif:
                for _tag, v in exif.items():
                    if isinstance(v, bytes):
                        v = _decode(v)
                    if not isinstance(v, str):
                        continue
                    s = v.lstrip("\x00").strip()
                    for pref in ("ASCII\x00\x00\x00", "UNICODE\x00"):
                        if s.startswith(pref):
                            s = s[len(pref):].strip()
                    low = s.lower()
                    if low.startswith("prompt:"):
                        out.setdefault("prompt", s[7:].strip())
                    elif low.startswith("workflow:"):
                        out.setdefault("workflow", s[9:].strip())
                    elif s.startswith("{") and '"class_type"' in s:
                        out.setdefault("prompt", s)
                    elif s.startswith("{") and '"nodes"' in s:
                        out.setdefault("workflow", s)
                    elif "Negative prompt:" in s or low.startswith("steps:"):
                        out.setdefault("parameters", s)
    except Exception:
        pass
    return out


def read_metadata(path):
    with open(path, "rb") as f:
        data = f.read()
    raw = _png_chunks(data) if data.startswith(PNG_SIG) else {}
    if "prompt" not in raw and "workflow" not in raw:
        for k, v in _pil_info(path).items():
            raw.setdefault(k, v)
    prompt = _json_or_none(raw.get("prompt"))
    workflow = _json_or_none(raw.get("workflow"))
    if not isinstance(prompt, dict):
        prompt = None
    if not isinstance(workflow, dict):
        workflow = None
    return raw, prompt, workflow


# ---------------------------------------------------------------- text from nodes
def _title(node, ntype):
    t = node.get("title")
    if t:
        return str(t)
    props = node.get("properties") or {}
    return str(props.get("Node name for S&R") or ntype)


def _widget_texts(node):
    named = node.get("widgets_values_named")
    if isinstance(named, dict):
        out = []
        for k in TEXT_KEYS:
            if k in named:
                out += _flatten(named[k])
        if out:
            return out
    wv = node.get("widgets_values")
    if isinstance(wv, dict):
        out = []
        for k in TEXT_KEYS:
            if k in wv:
                out += _flatten(wv[k])
        return out
    return _flatten(wv)


def _match(ntype, title, types):
    tl = [t.lower() for t in types]
    return ntype.lower() in tl or title.lower() in tl


def _from_workflow(wf, types, follow_links, include_bypassed):
    nodes = {}
    for n in wf.get("nodes") or []:
        if isinstance(n, dict) and n.get("id") is not None:
            nodes[str(n["id"])] = n
    for sg in ((wf.get("definitions") or {}).get("subgraphs") or []):
        for n in (sg.get("nodes") or []):
            if isinstance(n, dict) and n.get("id") is not None:
                nodes.setdefault(str(n["id"]), n)

    link_src = {}
    for l in wf.get("links") or []:
        if isinstance(l, (list, tuple)) and len(l) >= 3:
            link_src[l[0]] = str(l[1])
        elif isinstance(l, dict) and l.get("id") is not None:
            link_src[l["id"]] = str(l.get("origin_id"))

    def upstream(nid, seen, depth=0):
        n = nodes.get(nid)
        if n is None or depth > 16 or nid in seen:
            return []
        seen = seen | {nid}
        t = _widget_texts(n)
        if t:
            return t
        if not follow_links:
            return []
        for inp in n.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            src = link_src.get(inp.get("link"))
            if src:
                t = upstream(src, seen, depth + 1)
                if t:
                    return t
        return []

    cands = []
    for nid, n in nodes.items():
        ntype = str(n.get("type") or "")
        title = _title(n, ntype)
        if not _match(ntype, title, types):
            continue
        if not include_bypassed and n.get("mode", 0) in (2, 4):
            continue
        linked = [i for i in (n.get("inputs") or [])
                  if isinstance(i, dict) and i.get("link") is not None
                  and (i.get("name") in TEXT_KEYS or i.get("widget"))]
        text, via = "", "widget"
        if follow_links and linked:
            for i in linked:
                src = link_src.get(i["link"])
                if not src:
                    continue
                t = upstream(src, {nid})
                if t:
                    text, via = "\n".join(t), "link from #%s" % src
                    break
        if not text:
            text = "\n".join(_widget_texts(n))
            via = "widget (stale? input is linked)" if linked else "widget"
        if text.strip():
            cands.append({"id": nid, "type": ntype, "title": title,
                          "text": text.strip(), "via": via})
    return cands


def _from_api(pr, types, follow_links, include_bypassed):
    nodes = {str(k): v for k, v in pr.items()
             if isinstance(v, dict) and v.get("class_type")}

    def texts(nid, seen, depth=0):
        n = nodes.get(nid)
        if n is None or depth > 16 or nid in seen:
            return []
        seen = seen | {nid}
        inputs = n.get("inputs") or {}
        out = []
        for k in TEXT_KEYS:
            v = inputs.get(k)
            if v is not None and not _is_link(v):
                out += _flatten(v)
        if out:
            return out
        if not follow_links:
            return []
        for v in inputs.values():
            if _is_link(v):
                t = texts(str(v[0]), seen, depth + 1)
                if t:
                    return t
        return []

    cands = []
    for nid, n in nodes.items():
        ntype = str(n.get("class_type") or "")
        meta = n.get("_meta") or n.get("meta") or {}
        title = str(meta.get("title") or ntype)
        if not _match(ntype, title, types):
            continue
        t = texts(nid, set())
        if t:
            cands.append({"id": nid, "type": ntype, "title": title,
                          "text": "\n".join(t).strip(), "via": "inputs"})
    return cands

def load_image_tensors(path):
    """Полный аналог nodes.LoadImage.load_image: EXIF, RGB, alpha->mask, батч кадров."""
    if Image is None:
        raise RuntimeError("Pillow недоступен")
    img = _pillow(Image.open, path)
    images, masks = [], []
    w = h = None
    excluded_formats = ["MPO"]

    for frame in ImageSequence.Iterator(img):
        frame = _pillow(ImageOps.exif_transpose, frame)
        if frame.mode == "I":
            frame = frame.point(lambda x: x * (1 / 255))
        rgb = frame.convert("RGB")
        if w is None:
            w, h = rgb.size
        if rgb.size != (w, h):          # кадры другого размера пропускаем
            continue
        arr = np.array(rgb).astype(np.float32) / 255.0
        images.append(torch.from_numpy(arr)[None,])
        if "A" in frame.getbands():
            m = np.array(frame.getchannel("A")).astype(np.float32) / 255.0
            m = 1.0 - torch.from_numpy(m)
        else:
            m = torch.zeros((64, 64), dtype=torch.float32, device="cpu")
        masks.append(m.unsqueeze(0))

    if not images:
        raise ValueError("Не удалось декодировать изображение: %s" % path)
    if len(images) > 1 and img.format not in excluded_formats:
        return torch.cat(images, 0), torch.cat(masks, 0), w, h
    return images[0], masks[0], w, h
    
    
# ---------------------------------------------------------------- node
class PromptFromImageMetadata:
    CATEGORY = "utils/metadata"
    FUNCTION = "extract"
    RETURN_TYPES = ("STRING", "STRING", "INT", "STRING",
                    "IMAGE", "MASK", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "all_prompts", "count", "info",
                    "image", "mask", "width", "height", "image_path")
    OUTPUT_TOOLTIPS = ("Выбранный промпт",
                       "Все найденные промпты через separator",
                       "Сколько уникальных промптов найдено",
                       "JSON-отчёт: источник, узлы, id, предупреждения",
                       "Изображение (как из LoadImage)",
                       "Маска из альфа-канала (инвертированная)",
                       "Ширина после EXIF-ориентации",
                       "Высота после EXIF-ориентации",
                       "Абсолютный путь к файлу")
    DESCRIPTION = ("LoadImage + извлечение промпта из метаданных PNG "
                   "(prompt/workflow): easy showAnything / CLIPTextEncode, "
                   "несколько узлов, обход связей, выбор по id/индексу.")

    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir)
                 if os.path.isfile(os.path.join(input_dir, f))]
        if hasattr(folder_paths, "filter_files_content_types"):
            files = folder_paths.filter_files_content_types(files, ["image"])
        else:
            exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
            files = [f for f in files if f.lower().endswith(exts)]
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
                "node_types": ("STRING", {"default": ", ".join(DEFAULT_TYPES)}),
                "select": (["first", "last", "longest", "by_index", "all"],
                           {"default": "first"}),
                "index": ("INT", {"default": 0, "min": -1000, "max": 1000}),
                "node_id": ("STRING", {"default": ""}),
                "metadata_source": (["auto", "workflow", "prompt"],
                                    {"default": "auto"}),
                "follow_links": ("BOOLEAN", {"default": True}),
                "include_bypassed": ("BOOLEAN", {"default": False}),
                "separator": ("STRING", {"default": "\\n\\n"}),
            },
            "optional": {
                "image_path": ("STRING", {"default": ""}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, image, image_path="", **kwargs):
        if image_path and os.path.isfile(image_path):
            return True
        if not folder_paths.exists_annotated_filepath(image):
            return "Invalid image file: %s" % image
        return True

    @classmethod
    def IS_CHANGED(cls, image, image_path="", **kwargs):
        path = image_path if (image_path and os.path.isfile(image_path)) \
            else folder_paths.get_annotated_filepath(image)
        try:
            st = os.stat(path)
            return hashlib.sha256(
                ("%s|%s" % (st.st_mtime_ns, st.st_size)).encode()).hexdigest()
        except Exception:
            return float("nan")

    def extract(self, image, node_types, select, index, node_id,
                metadata_source, follow_links, include_bypassed, separator,
                image_path=""):
        path = image_path if (image_path and os.path.isfile(image_path)) \
            else folder_paths.get_annotated_filepath(image)
        sep = separator.replace("\\n", "\n").replace("\\t", "\t")
        types = [t.strip() for t in (node_types or "").split(",") if t.strip()] \
            or list(DEFAULT_TYPES)

        info = {"file": os.path.basename(path), "warnings": []}

        # ---------- 1. пиксели ----------
        try:
            img_t, mask_t, w, h = load_image_tensors(path)
        except Exception as e:
            img_t = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            mask_t = torch.zeros((1, 64, 64), dtype=torch.float32)
            w = h = 0
            info["warnings"].append("image decode error: %s" % e)

        def _out(prompt, all_prompts, count):
            info["image"] = {"width": w, "height": h,
                             "batch": int(img_t.shape[0])}
            return (prompt, all_prompts, count,
                    json.dumps(info, ensure_ascii=False, indent=2),
                    img_t, mask_t, w, h, path)

        # ---------- 2. метаданные ----------
        try:
            raw, pr, wf = read_metadata(path)
        except Exception as e:
            info["warnings"].append("metadata read error: %s" % e)
            return _out("", "", 0)

        info["metadata_keys"] = sorted(raw.keys())
        if not pr and not wf:
            info["warnings"].append("В файле нет метаданных ComfyUI "
                                    "(prompt/workflow). Работает как обычный LoadImage.")

        order = {"auto": ["workflow", "prompt"],
                 "workflow": ["workflow"],
                 "prompt": ["prompt"]}[metadata_source]
        graphs = {"workflow": wf, "prompt": pr}

        cands, used = [], None
        for src in order:
            g = graphs[src]
            if not g:
                continue
            cands = (_from_workflow(g, types, follow_links, include_bypassed)
                     if src == "workflow"
                     else _from_api(g, types, follow_links, include_bypassed))
            if cands:
                used = src
                break
        info["source"] = used

        if not cands:
            params = raw.get("parameters") or raw.get("Parameters")
            if isinstance(params, str) and params.strip():
                pos = params.split("Negative prompt:")[0].split("\nSteps:")[0]
                if pos.strip():
                    cands = [{"id": "-", "type": "parameters",
                              "title": "A1111 parameters",
                              "text": pos.strip(), "via": "parameters"}]
                    info["source"] = "parameters"

        prio = {t.lower(): i for i, t in enumerate(types)}
        cands.sort(key=lambda c: (prio.get(c["type"].lower(),
                                           prio.get(c["title"].lower(), len(prio))),
                                  _id_key(c["id"])))
        seen_texts, uniq = set(), []
        for c in cands:
            key = " ".join(c["text"].split())
            if key in seen_texts:
                continue
            seen_texts.add(key)
            uniq.append(c)
        cands = uniq

        info["found"] = [{"id": c["id"], "type": c["type"], "title": c["title"],
                          "chars": len(c["text"]), "via": c["via"]} for c in cands]

        all_prompts = sep.join(c["text"] for c in cands)
        chosen, prompt = None, ""

        wanted = (node_id or "").strip().lstrip("#")
        if wanted:
            hit = [c for c in cands if c["id"] == wanted]
            if hit:
                chosen = hit[0]
            else:
                info["warnings"].append("Узел #%s не найден среди кандидатов" % wanted)
        elif not cands:
            info["warnings"].append("Не найдено узлов с текстом: %s" % ", ".join(types))
        elif select == "first":
            chosen = cands[0]
        elif select == "last":
            chosen = cands[-1]
        elif select == "longest":
            chosen = max(cands, key=lambda c: len(c["text"]))
        elif select == "by_index":
            i = index if index >= 0 else len(cands) + index
            if 0 <= i < len(cands):
                chosen = cands[i]
            else:
                info["warnings"].append("index %s вне диапазона (0..%d)"
                                        % (index, len(cands) - 1))
                chosen = cands[0]
        elif select == "all":
            prompt = all_prompts
            info["selected"] = "all"

        if chosen is not None:
            prompt = chosen["text"]
            info["selected"] = chosen["id"]

        return _out(prompt, all_prompts, len(cands))

"""
ComfyUI-H3-Loop-Upscale-Bridge
Мост между ComfyUI-MiniMaxH3-Loop и латентными апскейлерами MiniMax H3
для двухпроходной генерации зацикленных видео.
"""

import torch

import comfy.model_management
import comfy.nested_tensor

# --- константы синхронизированы с ComfyUI-MiniMaxH3-Loop (__init__.py) ---
CLIP_LATENTS = 5                 # 5 латентных кадров на 17 пиксельных (1,4,4,4,4)
VIDEO_TAIL = 2                   # хвост лупа: 2 латентных кадра = 5 пиксельных
AUDIO_PER_CLIP = 17 * 40 / 24    # аудио-латентов на клип (аудио 40 лат/с, видео 24 fps)


def _audio_span(clips):
    # как audio_span() в Loop-узле
    return round(clips * AUDIO_PER_CLIP)


def _unpack_av(samples):
    """LATENT['samples'] -> (video [B,24,T,H,W], audio [B,32,2,Ta] | None)."""
    if getattr(samples, "is_nested", False):
        tensors = list(samples.tensors) if hasattr(samples, "tensors") else list(samples.unbind())
        if len(tensors) == 2:
            return tensors[0], tensors[1]
        if len(tensors) == 1:
            return tensors[0], None
        raise ValueError(f"[H3 Loop Bridge] Неожиданный nested-латент из {len(tensors)} тензоров.")
    if torch.is_tensor(samples):
        return samples, None
    raise ValueError("[H3 Loop Bridge] LATENT['samples'] не тензор и не NestedTensor.")


def _pack_av(video, audio):
    if audio is None:
        return {"samples": video}
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _check_video(video):
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(
            "[H3 Loop Bridge] Ожидается видео-латент MiniMax H3 формы [B,24,T,H,W], "
            f"получено {tuple(video.shape)}.")


class H3LoopUpscalePrep:
    """Снять хвост лупа и отделить аудио перед латентным апскейлом."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT", "LATENT", "H3_LOOP_INFO")
    RETURN_NAMES = ("video_latent", "av_latent", "loop_info")
    OUTPUT_TOOLTIPS = (
        "Чистое видео без хвоста лупа и без аудио (B,24,T,H,W). В LBH Latent Upscaler 2D/3D.",
        "Nested AV-латент без хвоста. Для MiniMax H3 Latent Upscale With Model / MMH3 Split Upscale.",
        "Служебная информация + нетронутое аудио. Прямо в Restore-узел.",
    )
    FUNCTION = "prep"
    CATEGORY = "video/MinimaxH3"
    DESCRIPTION = ("Готовит Loop-латент H3 (17k+5 кадров) к латентному апскейлу: снимает "
                   "2 хвостовых латентных кадра и хвост аудио, отделяет видео от аудио. "
                   "После апскейла верни хвост узлом MiniMax H3 Loop Upscale Restore.")

    def prep(self, latent):
        video, audio = _unpack_av(latent["samples"])
        _check_video(video)
        t = int(video.shape[2])
        if t < CLIP_LATENTS + VIDEO_TAIL or (t - VIDEO_TAIL) % CLIP_LATENTS != 0:
            raise ValueError(
                f"[H3 Loop Bridge] T={t}: это не Loop-латент H3. Длина видео должна быть "
                f"17k+5 кадров (107, 158, 209, ...), т.е. T=5k+2 латентных кадров.")
        clips = (t - VIDEO_TAIL) // CLIP_LATENTS
        core_t = t - VIDEO_TAIL

        video_core = video[:, :, :core_t].contiguous()

        audio_core = None
        orig_audio_t = 0
        if audio is not None:
            if audio.ndim != 4 or audio.shape[1] != 32:
                raise ValueError(
                    "[H3 Loop Bridge] Ожидается аудио-латент H3 [B,32,2,Ta], "
                    f"получено {tuple(audio.shape)}.")
            na = _audio_span(clips)
            orig_audio_t = int(audio.shape[-1])
            if orig_audio_t < na:
                raise ValueError(
                    f"[H3 Loop Bridge] Аудио короче лупа: {orig_audio_t} < {na} латентов.")
            audio_core = audio[..., :na].contiguous()

        info = {
            "clips": clips,
            "video_tail": VIDEO_TAIL,
            "orig_video_t": t,
            "core_video_t": core_t,
            "orig_audio_t": orig_audio_t,
            "core_audio_t": int(audio_core.shape[-1]) if audio_core is not None else 0,
            "audio": audio,  # полный оригинальный аудио-латент, включая его хвост
            "src_hw": (int(video.shape[3]), int(video.shape[4])),
        }

        dropped = [k for k in ("noise_mask", "batch_index") if k in latent]
        if dropped:
            print(f"[H3 Loop Bridge] Внимание: ключи {dropped} не переносятся через апскейл.")

        print(f"[H3 Loop Bridge] prep: видео T {t}->{core_t} (снят хвост {VIDEO_TAIL}), "
              f"аудио {orig_audio_t}->{info['core_audio_t']}, луп {clips * 17} кадров")
        return ({"samples": video_core}, _pack_av(video_core, audio_core), info)


class H3LoopUpscaleRestore:
    """Вернуть хвост лупа и аудио после латентного апскейла."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "loop_info": ("H3_LOOP_INFO",),
        }}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Nested AV-латент T=5k+2 с восстановленным хвостом. Во второй проход "
                       "с MiniMax H3 Loop или сразу в MiniMax H3 Loop Decode.",)
    FUNCTION = "restore"
    CATEGORY = "video/MinimaxH3"
    DESCRIPTION = ("Возвращает хвост лупа (копию первых 2 латентных кадров уже увеличенного "
                   "видео — так же его строит сам Loop-узел) и нетронутое аудио. Принимает "
                   "как обычное видео, так и nested AV-латент после апскейла.")

    def restore(self, latent, loop_info):
        video, audio_in = _unpack_av(latent["samples"])
        _check_video(video)
        tail = int(loop_info["video_tail"])
        core_t = int(loop_info["core_video_t"])
        orig_t = int(loop_info["orig_video_t"])
        t = int(video.shape[2])

        head = video[:, :, :tail]
        if t == core_t:
            # апскейлер прошёл только тело лупа -> дописываем хвост копией начала
            video_full = torch.cat([video, head.clone()], dim=2)
        elif t == orig_t:
            # хвост всё-таки прошёл через апскейлер -> перезаписываем его копией начала
            video_full = torch.cat([video[:, :, :core_t], head.clone()], dim=2)
        else:
            raise ValueError(
                f"[H3 Loop Bridge] Ожидалось T={core_t} (без хвоста) или T={orig_t} (с хвостом), "
                f"получено T={t}. Тот ли loop_info подключён?")

        # аудио: из входа (если апскейлер вернул nested AV) или сохранённое в loop_info
        audio = audio_in if audio_in is not None else loop_info.get("audio")
        orig_a = int(loop_info.get("orig_audio_t", 0))
        audio_full = audio
        if audio is not None and orig_a > 0:
            a = int(audio.shape[-1])
            if a < orig_a:
                need = orig_a - a
                if need > a:
                    raise ValueError(
                        f"[H3 Loop Bridge] Аудио слишком короткое: {a} латентов, "
                        f"нужно добрать {need}. Проверь цепочку узлов.")
                # хвост аудио = копия его начала (луп); Loop-узел всё равно строит его сам
                audio_full = torch.cat([audio, audio[..., :need].clone()], dim=-1)
            elif a > orig_a:
                raise ValueError(
                    f"[H3 Loop Bridge] Аудио длиннее оригинала: {a} > {orig_a}. "
                    "Тот ли loop_info подключён?")

        device = comfy.model_management.intermediate_device()
        video_full = video_full.contiguous().to(device)
        if audio_full is not None:
            audio_full = audio_full.contiguous().to(device)
        else:
            print("[H3 Loop Bridge] restore: аудио нет — на выходе только видео.")

        h, w = int(video_full.shape[3]), int(video_full.shape[4])
        sh, sw = loop_info.get("src_hw", (h, w))
        print(f"[H3 Loop Bridge] restore: видео T {t}->{int(video_full.shape[2])} (+хвост {tail}), "
              f"{sw * 16}x{sh * 16}->{w * 16}x{h * 16}px, "
              f"аудио {int(audio_full.shape[-1]) if audio_full is not None else 0} латентов")
        return (_pack_av(video_full, audio_full),)



NODE_CLASS_MAPPINGS = {
    "ImageScaleToTotalPixelsRound64": ImageScaleToTotalPixelsRound64,
    "ImageScaleTotalMegapixelsCropRound": ImageScaleTotalMegapixelsCropRound,
    "ImageBlendLighter": ImageBlendLighter,
    "ImageOffset": ImageOffset,
    "RGBtoRYGCBM": RGBtoRYGCBM,
    "RYGCBMtoRGB": RYGCBMtoRGB,
    "ExtractImageChannel": ExtractImageChannel,
    "MatchRYGCBMColors": MatchRYGCBMColors,
    "TextCommaToWeighted": TextCommaToWeighted,
    "TextCommaToRandomWeighted": TextCommaToRandomWeighted,
    "RGBtoLAB": RGBtoLAB,
    "LABtoRGB": LABtoRGB,
    "ImageMirrorPad": ImageMirrorPad,
    "ImageCropBorders": ImageCropBorders,
    "ImageStitcher": ImageStitcher,
    "ImageScaleToQwen": ImageScaleToQwen,
    "RandomDecreasing01Sequence": RandomDecreasing01Sequence,
    "LTXVLatentTrim": LTXVLatentTrim,
    "LTXVLatentConcat": LTXVLatentConcat,
    "PiDLatentTileSplit": PiDLatentTileSplit,
    "PiDImagesTileMerge": PiDImagesTileMerge,
    "LatentBatchToLatentList": LatentBatchToLatentList,
    "LatentListToLatentBatch": LatentListToLatentBatch,
    "LatentPermute": LatentPermute,
    "LatentConcatDim":LatentConcatDim,
    "RadialGradientMask": RadialGradientMaskNode,
    "ImageJoin": ImageJoin,
    "ImageBrightnessMultiplier": ImageBrightnessMultiplier,
    "PromptFromImageMetadata": PromptFromImageMetadata,
    "H3LoopUpscalePrep": H3LoopUpscalePrep,
    "H3LoopUpscaleRestore": H3LoopUpscaleRestore,
}