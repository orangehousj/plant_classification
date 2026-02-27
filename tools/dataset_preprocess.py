import os 
import random
# ---------------------------
# 参数配置区
# ---------------------------
images_folder = "/root/project1/project2/plant_classification/dataset/images"
train_txt = "/root/project1/project2/plant_classification/dataset/label_file/train.txt"
val_txt = "/root/project1/project2/plant_classification/dataset/label_file/val.txt"
test_txt = "/root/project1/project2/plant_classification/dataset/label_file/test.txt"
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

seed = 42  # 固定随机种子，保证可复现

# ---------------------------
# 核心逻辑
# ---------------------------

def generate_txt_labels():
    """
    生成 train / val / test 三个 txt 文件
    每行格式：
    relative_path<TAB>label
    """

    assert abs(train_ratio+val_ratio+test_ratio - 1.0) <1e-6, \
        "train / val / test 比例之和必须为 1"
    # 1. 获取并排序类别文件夹
    class_names = sorted([
        d for d in os.listdir(images_folder)
        if os.path.isdir(os.path.join(images_folder,d))
    ])
    # 2. 自动生成 label（按 sorted 顺序）
    label_map = {name: idx for idx, name in enumerate(class_names)}

    print("自动生成的类别映射：")
    for k,v in label_map.items():
        print(f"{k} -> {v}")

    # 3. 收集所有样本
    samples = []
    for class_name in class_names:
        class_dir = os.path.join(images_folder,class_name)
        label = label_map[class_name]

        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith((".jpg",".png",".jpeg")):
                rel_path = os.path.join(class_name,img_name)
                samples.append((rel_path,label))

    # 4. 固定随机种子并打乱
    random.seed(seed)
    random.shuffle(samples)

    # 5. 按比例切分
    total = len(samples)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_data  = samples[:train_end]
    val_data    = samples[train_end:val_end]
    test_data   = samples[val_end:]

    # 6. 写入 txt 文件
    os.makedirs(os.path.dirname(train_txt),exist_ok=True)

    def write_txt(path, data):
        with open(path,"w") as f:
            for rel_path, label in data:
                f.write(f"{rel_path}\t{label}\n")
    write_txt(train_txt, train_data)
    write_txt(val_txt, val_data)
    write_txt(test_txt, test_data)

    print("\n数据集划分完成：")
    print(f"Total：{total}")
    print(f"Train：{len(train_data)}")
    print(f"Val  ：{len(val_data)}")
    print(f"Test ：{len(test_data)}")
    print(f"TXT 文件路径：{os.path.dirname(train_txt)}")

if __name__ == "__main__":
    generate_txt_labels()


