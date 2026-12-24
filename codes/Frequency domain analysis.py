import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time


def frequency_analysis_single_image(image_path, output_dir, filter_type='lowpass', cutoff_radius=30,
                                    save_spectrum=True):
    """
    对单张图像进行频域分析
    :param image_path: 输入图像路径
    :param output_dir: 输出目录
    :param filter_type: 滤波器类型 ('lowpass', 'highpass', 'bandpass', 'none')
    :param cutoff_radius: 截止半径（低通/高通滤波器）
    :param save_spectrum: 是否保存频谱图
    """
    try:
        # 1. 读取图像
        img = cv2.imread(image_path)
        if img is None:
            print(f"无法读取图像: {image_path}")
            return

        # 转换为灰度图（如果是彩色图）
        if len(img.shape) == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img

        # 2. 傅里叶变换
        dft = np.fft.fft2(img_gray)
        dft_shift = np.fft.fftshift(dft)

        # 3. 计算幅度谱（用于可视化）
        magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)

        # 4. 创建滤波器（如果需要）
        rows, cols = img_gray.shape
        crow, ccol = rows // 2, cols // 2

        if filter_type != 'none':
            # 创建距离矩阵
            u = np.arange(rows)
            v = np.arange(cols)
            u, v = np.meshgrid(u, v, indexing='ij')
            D = np.sqrt((u - crow) ** 2 + (v - ccol) ** 2)

            # 不同类型的滤波器
            if filter_type == 'lowpass':
                # 理想低通滤波器
                H = np.zeros((rows, cols))
                H[D <= cutoff_radius] = 1

            elif filter_type == 'highpass':
                # 理想高通滤波器
                H = np.ones((rows, cols))
                H[D <= cutoff_radius] = 0

            elif filter_type == 'bandpass':
                # 带通滤波器
                inner_radius = cutoff_radius * 0.5
                outer_radius = cutoff_radius * 1.5
                H = np.zeros((rows, cols))
                H[(D >= inner_radius) & (D <= outer_radius)] = 1

            elif filter_type == 'gaussian_lowpass':
                # 高斯低通滤波器（减少振铃效应）
                H = np.exp(-(D ** 2) / (2 * (cutoff_radius ** 2)))

            elif filter_type == 'gaussian_highpass':
                # 高斯高通滤波器
                H = 1 - np.exp(-(D ** 2) / (2 * (cutoff_radius ** 2)))

            # 应用滤波器
            dft_shift_filtered = dft_shift * H
        else:
            dft_shift_filtered = dft_shift
            H = np.ones((rows, cols))  # 全通滤波器

        # 5. 逆傅里叶变换
        dft_ishift = np.fft.ifftshift(dft_shift_filtered)
        img_back = np.fft.ifft2(dft_ishift)
        img_back = np.abs(img_back)

        # 6. 归一化到0-255
        img_back_normalized = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 7. 保存结果
        filename = Path(image_path).stem
        output_path = os.path.join(output_dir, f"{filename}_filtered.png")
        cv2.imwrite(output_path, img_back_normalized)

        # 8. 保存频谱图（如果需要）
        if save_spectrum:
            # 频谱可视化
            spectrum_normalized = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            spectrum_path = os.path.join(output_dir, f"{filename}_spectrum.png")
            cv2.imwrite(spectrum_path, spectrum_normalized)

            # 滤波器可视化
            filter_normalized = cv2.normalize(H, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            filter_path = os.path.join(output_dir, f"{filename}_filter.png")
            cv2.imwrite(filter_path, filter_normalized)

        print(f"✓ 处理完成: {filename}")

        return {
            'filename': filename,
            'input_shape': img_gray.shape,
            'output_path': output_path
        }

    except Exception as e:
        print(f"✗ 处理失败 {image_path}: {str(e)}")
        return None


def batch_frequency_analysis(input_dir, output_dir, filter_type='lowpass',
                             cutoff_radius=30, save_spectrum=True,
                             num_workers=4, use_multiprocessing=False):
    """
    批量处理文件夹内的所有图像
    :param input_dir: 输入文件夹路径
    :param output_dir: 输出文件夹路径
    :param filter_type: 滤波器类型
    :param cutoff_radius: 截止半径
    :param save_spectrum: 是否保存频谱图
    :param num_workers: 并行工作线程数
    :param use_multiprocessing: 是否使用多进程（CPU密集型任务用多进程）
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有图像文件
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
    image_files = []

    for root, _, files in os.walk(input_dir):
        for file in files:
            if Path(file).suffix.lower() in image_extensions:
                image_files.append(os.path.join(root, file))

    if not image_files:
        print("在输入目录中没有找到图像文件")
        return []

    print(f"找到 {len(image_files)} 个图像文件")
    print("开始处理...")
    start_time = time.time()

    results = []

    if num_workers > 1:
        # 使用并行处理
        executor_class = ProcessPoolExecutor if use_multiprocessing else ThreadPoolExecutor

        with executor_class(max_workers=num_workers) as executor:
            # 准备参数
            futures = []
            for img_path in image_files:
                future = executor.submit(
                    frequency_analysis_single_image,
                    img_path, output_dir, filter_type,
                    cutoff_radius, save_spectrum
                )
                futures.append(future)

            # 收集结果
            for future in futures:
                result = future.result()
                if result:
                    results.append(result)
    else:
        # 单线程处理
        for img_path in image_files:
            result = frequency_analysis_single_image(
                img_path, output_dir, filter_type,
                cutoff_radius, save_spectrum
            )
            if result:
                results.append(result)

    elapsed_time = time.time() - start_time
    print(f"\n处理完成！")
    print(f"总耗时: {elapsed_time:.2f} 秒")
    print(f"平均每张: {elapsed_time / len(image_files):.2f} 秒")
    print(f"成功处理: {len(results)}/{len(image_files)} 张图像")
    print(f"输出目录: {output_dir}")

    return results


def create_summary_report(results, output_dir):
    """创建处理结果的汇总报告"""
    if not results:
        return

    report_path = os.path.join(output_dir, "processing_report.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("图像频域分析处理报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"处理时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"处理总数: {len(results)} 张图像\n\n")

        f.write("处理详情:\n")
        f.write("-" * 60 + "\n")

        for i, result in enumerate(results, 1):
            f.write(f"{i:3d}. {result['filename']:<30} 尺寸: {result['input_shape']}\n")
            f.write(f"     输出: {Path(result['output_path']).name}\n")

    print(f"报告已保存: {report_path}")


def main():
    """主函数：配置参数并执行批量处理"""
    # ============ 配置参数 ============
    INPUT_DIR = "x3"  # 输入图像文件夹
    OUTPUT_DIR = "output_analysis"  # 输出文件夹

    # 滤波器选项
    FILTER_TYPE = "gaussian_highpass"  # 可选: 'lowpass', 'highpass', 'bandpass',
    # 'gaussian_lowpass', 'gaussian_highpass', 'none'
    CUTOFF_RADIUS = 30  # 截止频率半径（像素）

    # 处理选项
    SAVE_SPECTRUM = True  # 是否保存频谱图
    NUM_WORKERS = 4  # 并行工作线程数（0为单线程）
    USE_MULTIPROCESSING = False  # 对于CPU密集型任务使用多进程

    # ============ 执行处理 ============
    print("开始批量图像频域分析...")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"滤波器类型: {FILTER_TYPE}")
    print(f"截止半径: {CUTOFF_RADIUS}")
    print(f"并行处理: {'是' if NUM_WORKERS > 1 else '否'}")
    print("=" * 50)

    # 执行批量处理
    results = batch_frequency_analysis(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        filter_type=FILTER_TYPE,
        cutoff_radius=CUTOFF_RADIUS,
        save_spectrum=SAVE_SPECTRUM,
        num_workers=NUM_WORKERS,
        use_multiprocessing=USE_MULTIPROCESSING
    )

    # 创建处理报告
    if results:
        create_summary_report(results, OUTPUT_DIR)

        # 可选：显示示例结果
        show_example_results(OUTPUT_DIR)


def show_example_results(output_dir):
    """显示示例处理结果（选做）"""
    import glob

    # 查找处理后的图像
    processed_images = glob.glob(os.path.join(output_dir, "*_filtered.png"))

    if processed_images and len(processed_images) >= 3:
        print("\n示例处理结果:")
        fig, axes = plt.subplots(3, 3, figsize=(12, 10))

        for i, img_path in enumerate(processed_images[:3]):  # 显示前3个
            # 读取原始图像、处理后图像和频谱图
            filtered = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            # 尝试读取频谱图
            base_name = Path(img_path).stem.replace('_filtered', '')
            spectrum_path = os.path.join(output_dir, f"{base_name}_spectrum.png")
            filter_path = os.path.join(output_dir, f"{base_name}_filter.png")

            spectrum = cv2.imread(spectrum_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(spectrum_path) else None
            filter_img = cv2.imread(filter_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(filter_path) else None

            # 显示
            axes[i, 0].imshow(filtered, cmap='gray')
            axes[i, 0].set_title(f'Filtered Image {i + 1}')
            axes[i, 0].axis('off')

            if spectrum is not None:
                axes[i, 1].imshow(spectrum, cmap='gray')
                axes[i, 1].set_title('Spectrum')
                axes[i, 1].axis('off')

            if filter_img is not None:
                axes[i, 2].imshow(filter_img, cmap='gray')
                axes[i, 2].set_title('Filter')
                axes[i, 2].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "example_results.png"), dpi=150)
        print(f"示例结果图已保存: {os.path.join(output_dir, 'example_results.png')}")

        # 可选：显示图像
        # plt.show()


# ============ 进阶功能：更多滤波器类型 ============

def butterworth_filter(shape, cutoff, n=2):
    """巴特沃斯滤波器"""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows)
    v = np.arange(cols)
    u, v = np.meshgrid(u, v, indexing='ij')
    D = np.sqrt((u - crow) ** 2 + (v - ccol) ** 2)
    H = 1 / (1 + (D / cutoff) ** (2 * n))
    return H


def laplacian_filter(shape):
    """拉普拉斯滤波器（边缘检测）"""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    u, v = np.meshgrid(v, u)
    H = -4 * np.pi ** 2 * (u ** 2 + v ** 2)
    return H


def notch_filter(shape, notch_centers, notch_size=10):
    """陷波滤波器（去除特定频率干扰）"""
    rows, cols = shape
    H = np.ones((rows, cols))

    for center in notch_centers:
        u_center, v_center = center
        u = np.arange(rows)
        v = np.arange(cols)
        u, v = np.meshgrid(u, v, indexing='ij')
        D = np.sqrt((u - u_center) ** 2 + (v - v_center) ** 2)
        H[D <= notch_size] = 0

        # 对称位置也要去除
        D_sym = np.sqrt((u - (rows - u_center)) ** 2 + (v - (cols - v_center)) ** 2)
        H[D_sym <= notch_size] = 0

    return H


# ============ 使用示例 ============
if __name__ == "__main__":
    # 方式1：直接运行主函数
    main()

    # 方式2：自定义配置运行
    """
    # 自定义参数
    custom_params = {
        'input_dir': 'my_images',
        'output_dir': 'analysis_results',
        'filter_type': 'highpass',  # 使用高通滤波器
        'cutoff_radius': 50,
        'save_spectrum': True,
        'num_workers': 8,
        'use_multiprocessing': True  # 对于大量图像使用多进程
    }

    results = batch_frequency_analysis(**custom_params)
    """
