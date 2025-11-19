import os
import random
import csv
import tkinter as tk
from tkinter import Label, Button
import tkinter.font as tkFont
from PIL import Image, ImageTk
import time

'''Variable definitions and initialization'''
IMAGE_FOLDER = r"your root folder"
CSV_FILE = r"your root folder"

MAX_COMPARISONS = 10
compared_pairs = set()

'''Load historical comparison data'''
if os.path.exists(CSV_FILE):
    with open(CSV_FILE, "r", newline="") as f:
        reader = csv.reader(f)
        comparisons = list(reader)
        for row in comparisons:
            img1, img2, _, _ = row
            pair = tuple(sorted([img1, img2]))
            compared_pairs.add(pair)
else:
    comparisons = []

'''Count image comparisons'''
image_counts = {}
for row in comparisons:
    img1, img2, _, _ = row
    image_counts[img1] = image_counts.get(img1, 0) + 1
    image_counts[img2] = image_counts.get(img2, 0) + 1

'''Filter images needing more comparisons'''
all_images = [img for img in os.listdir(IMAGE_FOLDER) if img.endswith((".png", ".jpg", ".jpeg"))]
remaining_images = [img for img in all_images if image_counts.get(img, 0) < MAX_COMPARISONS]

'''Exit if not enough images'''
if len(remaining_images) < 2:
    print("Not enough images for comparison.")
    exit()

'''Create Tkinter GUI'''
root = tk.Tk()
root.title("Campus Street View Comparison")
root.geometry("1400x800")
root.configure(bg="#F5F5F5")

# ---------------------- Title ----------------------
title_font = tkFont.Font(family='Arial', size=28, weight='bold')
title_label = Label(root, text="Campus Street View Comparison", font=title_font, bg="#F5F5F5")
title_label.pack(pady=20)

# ---------------------- Image Display Area ----------------------
display_frame = tk.Frame(root, bg="#F5F5F5")
display_frame.pack(fill="both", expand=True, padx=14)

left_label = Label(display_frame)
left_label.pack(side="left", expand=True, padx=14)

right_label = Label(display_frame)
right_label.pack(side="right", expand=True, padx=14)

# ---------------------- Button Area ----------------------
button_frame = tk.Frame(root, bg="#F5F5F5")
button_frame.pack(pady=20)

# ---------------------- Progress Label ----------------------
progress_font = tkFont.Font(family='Arial', size=18)
progress_label = Label(root, text="", font=progress_font, bg="#F5F5F5")
progress_label.pack(pady=8)

'''Update progress display'''
def update_progress():
    total_comparisons = len(comparisons)
    remaining_comparisons = sum(MAX_COMPARISONS - image_counts.get(img, 0) for img in all_images) // 2
    progress_label.config(text=f"Compared: {total_comparisons} | Remaining: {remaining_comparisons}")

'''Load two new images'''
def load_new_images():
    global img1, img2, left_img_tk, right_img_tk, start_time

    available_images = [img for img in remaining_images if image_counts.get(img, 0) < MAX_COMPARISONS]
    if len(available_images) < 2:
        root.quit()
        return

    sorted_images = sorted(available_images, key=lambda x: image_counts.get(x, 0))
    img1, img2 = random.sample(sorted_images[:min(10, len(sorted_images))], 2)

    pair = tuple(sorted([img1, img2]))
    while pair in compared_pairs:
        img1, img2 = random.sample(sorted_images[:min(10, len(sorted_images))], 2)
        pair = tuple(sorted([img1, img2]))
    compared_pairs.add(pair)

    img1_path = os.path.join(IMAGE_FOLDER, img1)
    img2_path = os.path.join(IMAGE_FOLDER, img2)

    left_img_pil = Image.open(img1_path).resize((640, 560))
    right_img_pil = Image.open(img2_path).resize((640, 560))

    left_img_tk = ImageTk.PhotoImage(left_img_pil)
    right_img_tk = ImageTk.PhotoImage(right_img_pil)

    left_label.config(image=left_img_tk)
    left_label.image = left_img_tk
    right_label.config(image=right_img_tk)
    right_label.image = right_img_tk

    start_time = time.time()

'''Record user's choice'''
def record_choice(choice):
    global comparisons

    end_time = time.time()
    time_taken = end_time - start_time

    if time_taken < 0.5:
        load_new_images()
        update_progress()
        return

    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not os.path.exists(CSV_FILE):
            writer.writerow(["Left", "Right", "Safer", "ResponseTime"])
        writer.writerow([img1, img2, img1 if choice == "left" else (img2 if choice == "right" else "Equal"), time_taken])

    image_counts[img1] = image_counts.get(img1, 0) + 1
    image_counts[img2] = image_counts.get(img2, 0) + 1

    remaining_images[:] = [img for img in all_images if image_counts.get(img, 0) < MAX_COMPARISONS]

    with open(CSV_FILE, "r", newline="") as f:
        comparisons = list(f.readlines())

    load_new_images()
    update_progress()

'''Create interaction buttons'''
button_font = tkFont.Font(family='Arial', size=18, weight='bold')
btn_left = Button(button_frame,
                  text="←\nSafer",
                  font=button_font,
                  command=lambda: record_choice("left"),
                  width=5, height=2,
                  bg="#4CAF50", fg="white",
                  highlightthickness=0,
                  relief="ridge")
btn_left.grid(row=0, column=0, padx=20, pady=8)

btn_equal = Button(button_frame,
                   text="=\nEqual",
                   font=button_font,
                   command=lambda: record_choice("="),
                   width=5, height=2,
                   bg="#666666", fg="white",
                   highlightthickness=0,
                   relief="ridge")
btn_equal.grid(row=0, column=1, padx=20, pady=8)

btn_right = Button(button_frame,
                   text="→\nSafer",
                   font=button_font,
                   command=lambda: record_choice("right"),
                   width=5, height=2,
                   bg="#FF4444", fg="white",
                   highlightthickness=0,
                   relief="ridge")
btn_right.grid(row=0, column=2, padx=20, pady=8)

'''Run program'''
update_progress()
load_new_images()
root.mainloop()