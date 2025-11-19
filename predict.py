import pandas as pd
import torch
from PIL import Image
from train import Classifier
from torchvision import transforms
import os
from tqdm import tqdm

model_tag = 'safer'  # 'safer', 'more_beautiful', 'livelier'

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用的设备是: {device}')

    net = Classifier()
    net.to(device)
    model_path = r'E:\桌面\output\resnet18\safer（原始数据集）\best_model.pth'
    net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    net.eval()

    root_folder = r'E:\桌面\spider\dir\preception'
    output_dir = os.path.join(r'E:\桌面\score', model_tag)
    os.makedirs(output_dir, exist_ok=True)

    subfolders = [os.path.join(root_folder, d) for d in os.listdir(root_folder)
                  if os.path.isdir(os.path.join(root_folder, d))]

    for image_folder in subfolders:
        folder_name = os.path.basename(image_folder)
        output_csv_path = os.path.join(output_dir, f'{folder_name}.csv')

        image_files = [f for f in os.listdir(image_folder)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if os.path.exists(output_csv_path):
            df = pd.read_csv(output_csv_path)
            if 'image_name' not in df.columns:
                df = pd.DataFrame()
        else:
            df = pd.DataFrame()

        with torch.no_grad():
            for image_name in tqdm(image_files, desc=f"{folder_name} 处理中"):
                image_path = os.path.join(image_folder, image_name)
                try:
                    img = Image.open(image_path).convert("RGB")
                    img = transform(img).unsqueeze(0).to(device)

                    pred = net(img)[0]
                    probs = torch.exp(pred)
                    prob = probs[1].item()
                    label = 1 if prob >= 0.5 else 0

                    if 'image_name' in df.columns and image_name in df['image_name'].values:
                        df.loc[df['image_name'] == image_name, f'predict_score_{model_tag}'] = prob
                        df.loc[df['image_name'] == image_name, f'label_{model_tag}'] = label
                    else:
                        new_row = {
                            'image_name': image_name,
                            f'predict_score_{model_tag}': prob,
                            f'label_{model_tag}': label
                        }
                        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

                except:
                    continue

        df.to_csv(output_csv_path, index=False)
        print(f"{folder_name} 预测结果已保存到: {output_csv_path}")