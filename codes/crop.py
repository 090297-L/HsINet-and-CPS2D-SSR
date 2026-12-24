from PIL import Image

def split_image(image_path, output_folder, rows, cols):
    # 打开原始图像
    image = Image.open(image_path)

    # 获取图像的宽度和高度
    width, height = image.size

    # 计算每个切割图像的宽度和高度
    crop_width = width // cols
    crop_height = height // rows

    # 切割图像并保存
    for i in range(rows):
        for j in range(cols):
            crop_box = (j * crop_width, i * crop_height, (j + 1) * crop_width, (i + 1) * crop_height)
            cropped_image = image.crop(crop_box)
            output_path = f"{output_folder}/crop_{i}_{j}.png"
            cropped_image.save(output_path)

        # 使用示例


image_path = "E:/python_code/Super_Resolution/MMISNet/codes/data/UCMerced_LandUse/NEU_B/Image_20231116212908295.bmp"  # 原始图像路径
output_folder = "E:/python_code/Super_Resolution/MMISNet/codes/data/UCMerced_LandUse/NEU_BS64"  # 输出文件夹路径
rows = 80  # 切割的行数
cols = 80  # 切割的列数

split_image(image_path, output_folder, rows, cols)