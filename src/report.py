"""Build reports/project_report.pdf from the saved results.
Run: python -m src.report --name "Your Name" --repo <url>"""
import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .data import pretty

STYLES = getSampleStyleSheet()
STYLES["BodyText"].fontSize = 10
STYLES["BodyText"].leading = 14


def para(text, style="BodyText"):
    return Paragraph(text, STYLES[style])


def table(rows, widths=None):
    if widths:  # wrap long text cells
        small = STYLES["BodyText"].clone("cell", fontSize=8.5, leading=10.5)
        rows = [[Paragraph(c, small) if isinstance(c, str) and len(c) > 30 else c for c in r]
                for r in rows]
    result = Table(rows, hAlign="LEFT", repeatRows=1, colWidths=widths)
    result.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8f7")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return result


def figure(path, caption, width=15 * cm, max_height=8.5 * cm):
    w, h = ImageReader(str(path)).getSize()
    scale = min(width / w, max_height / h)
    return [Image(str(path), w * scale, h * scale), para(f"<i>{caption}</i>"), Spacer(1, 6)]


def pipeline():
    steps = ["Leaf photos (3 crops, 15 classes)", "Resize to 96x96, remove exact repeats",
             "Group near-identical photos (same class)", "Grouped, stratified split 71 / 14 / 14",
             "Train plain CNN and small ResNet (augmentation)", "Choose model on validation set",
             "One test evaluation, error and robustness analysis",
             "Export to NumPy, local web demo"]
    drawing = Drawing(450, len(steps) * 34)
    for i, step in enumerate(steps):
        y = (len(steps) - 1 - i) * 34 + 10
        drawing.add(Rect(70, y, 310, 22, rx=4, fillColor=colors.HexColor("#dce8f7")))
        drawing.add(String(225, y + 7, step, textAnchor="middle", fontSize=9.5))
        if i < len(steps) - 1:
            drawing.add(Line(225, y, 225, y - 8))
            drawing.add(Polygon([221, y - 7, 229, y - 7, 225, y - 12], fillColor=colors.black))
    return drawing


def build(name, repo, out_dir="results", target="reports/project_report.pdf"):
    out = Path(out_dir)
    m = json.loads((out / "metrics.json").read_text())
    d = json.loads((out / "diagnostics.json").read_text())
    info, sel = m["dataset"], m["selected_model"]
    best, plain = m["models"][sel], m["models"]["plain" if sel != "plain" else "resnet"]
    test_acc, n_test = best["test"]["accuracy"], info["test"]
    half = 1.96 * math.sqrt(test_acc * (1 - test_acc) / n_test)
    ab = m["abstention"]
    classes = info["classes"]
    sel_name = "small ResNet-style network" if sel == "resnet" else "plain CNN"
    Path(target).parent.mkdir(exist_ok=True)
    s = []

    def head(text):
        s.extend([CondPageBreak(4 * cm), para(text, "Heading1")])

    def sub(text):
        s.extend([CondPageBreak(3 * cm), para(text, "Heading2")])

    def text(*items):
        for item in items:
            s.extend([para(item), Spacer(1, 5)])

    def bullets(*items):
        s.extend(para(f"• {item}") for item in items)
        s.append(Spacer(1, 5))

    s += [Spacer(1, 5 * cm), para("Plant Leaf Disease Classification", "Title"),
          para("Bleep Education Internship, Week 2 (Deep Learning), DL-02", "Heading3"),
          Spacer(1, 1 * cm), para(f"Name: {escape(name)}"), para(f"Repository: {escape(repo)}"),
          Spacer(1, 2 * cm),
          para("<b>Educational project only. Not a substitute for advice from an agricultural "
               "expert.</b>"), PageBreak()]

    head("1. Abstract")
    text(f"This project trains neural networks to recognise healthy and diseased leaves of "
         f"pepper, potato and tomato plants from photographs ({len(classes)} classes, "
         f"{info['images_used']:,} images from the PlantVillage dataset). A plain CNN and a small "
         f"ResNet-style network were trained from scratch and compared. Photos that look nearly "
         f"identical were kept on the same side of the train/validation/test split to avoid "
         f"leakage. The {sel_name} was chosen on validation data and reached "
         f"{test_acc:.1%} accuracy (macro-F1 {best['test']['macro_f1']:.3f}) on {n_test:,} "
         f"unseen test images. The most frequent mistake was confusing late blight on tomato with late "
         f"blight on potato. The model is fragile to noise and blur and was never tested on field photos, so the result "
         f"describes clean, lab-style images only.")
    head("2. Introduction")
    text("Crop diseases reduce yields, and small farms often lack quick access to an expert. "
         "Image classifiers trained on labelled leaf photos are a common research route toward "
         "early, low-cost checks (Mohanty et al., 2016). Reported accuracy on PlantVillage is "
         "high, but the photos are taken one leaf at a time against a plain background, so "
         "accuracy on that data says little about accuracy in a field.",
         "This project asks how well small networks trained from scratch can do on that data, "
         "how reliably the figure was measured, and where the model breaks.")
    head("3. Problem statement and objectives")
    text("<b>Problem:</b> identify the supported healthy and diseased leaf categories from images.")
    bullets("Split and preprocess the data without leaking near-identical photos across splits.",
            "Compare two network designs fairly, selecting between them on validation data only.",
            "Report training and validation curves, held-out test results and an error analysis.",
            "Provide a working inference demonstration that admits when it is unsure.")

    head("4. Dataset description")
    text(f"PlantVillage, Kaggle copy by emmarex (Hughes and Salathe, 2015). It holds colour "
         f"photographs of single leaves on plain backgrounds. The downloaded archive contained "
         f"every image twice; after removing those and {info['exact_duplicates_removed']} further "
         f"byte-identical files, {info['images_used']:,} images remain. The photos were reduced to "
         f"{info['image_size']}x{info['image_size']} pixels on the author's computer before they "
         f"were uploaded for training, so fine detail is lost. The licence is stated on the "
         f"Kaggle page and should be checked before reuse.")
    s.append(table([["Class", "Images"], *[[pretty(c), f"{n:,}"] for c, n in
                                           zip(classes, info["images_per_class"])]]))
    text("The classes are imbalanced: the largest has about "
         f"{max(info['images_per_class']) / min(info['images_per_class']):.0f} times more images "
         "than the smallest, which is why macro-averaged F1 and per-class results are reported.")
    s += figure(out / "class_distribution.png", "Figure 1. Images per class.", max_height=6.5 * cm)
    s += figure(out / "samples_per_class.png", "Figure 2. One random example per class.",
                max_height=7.5 * cm)

    head("5. Tools, technologies and architecture")
    s.append(table([["Purpose", "Tool"], ["Language", "Python 3.13"],
                    ["Training", "PyTorch 2.15 (CPU, 2 cores)"],
                    ["Data and metrics", "NumPy, Pillow, scikit-learn"],
                    ["Plots and report", "Matplotlib, ReportLab"], ["Testing", "pytest"],
                    ["Demo", "Python http.server, NumPy inference"]]))
    s += [Spacer(1, 8), pipeline(), para("<i>Figure 3. Workflow.</i>"), Spacer(1, 6)]
    s.append(table([["Model", "Layers", "Parameters"],
                    ["Plain CNN", "4 x (3x3 conv, batch-norm, ReLU, max-pool) with 16, 32, 64, 128 "
                     "channels; global average pooling; dropout 0.2; linear",
                     f"{m['models']['plain']['parameters']:,}"],
                    ["Small ResNet", "Stride-2 3x3 conv stem (24 channels); 4 residual blocks "
                     "(24, 48, 96, 192 channels, stride 1, 2, 2, 2); global average pooling; "
                     "dropout 0.2; linear", f"{m['models']['resnet']['parameters']:,}"]],
                   widths=[2.4 * cm, 11.4 * cm, 2.6 * cm]))
    text("Both networks were written from scratch. Pretrained weights could not be downloaded in "
         "the build environment, so no transfer learning was used.")

    head("6. Methodology and implementation")
    sub("Preprocessing and leakage control")
    bullets("Images are resized to 96x96 and normalised with the training-set channel mean and "
            "standard deviation.",
            "Near-identical photos are found by correlating 24x24 colour thumbnails of images of "
            "the same class, trying all 8 flips and rotations; pairs with correlation of at "
            f"least {info['dup_similarity']} are grouped. {info['images_in_multi_image_groups']} "
            f"images fall into groups; the largest group has {info['largest_group']} images.",
            f"A grouped, class-stratified split gives {info['train']:,} training, "
            f"{info['validation']:,} validation and {info['test']:,} test images; groups never "
            "cross a split (checked by an assertion).",
            "Model choice, best epoch and the confidence cut-off use the validation set only; "
            "the test set is evaluated once at the end.")
    sub("Training")
    bullets("Augmentation (training only): random flips and 90-degree turns, brightness and "
            "contrast change of up to 20%, shifts of up to 6 pixels.",
            f"AdamW (weight decay 1e-4), one-cycle learning-rate schedule with peak "
            f"{m['settings']['lr']}, batch size {m['settings']['batch']}, "
            f"{m['settings']['epochs']} epochs, label smoothing 0.05, loss weights proportional to "
            "the inverse square root of class frequency, seed 42.",
            f"The epoch with the best validation macro-F1 is kept (epoch {best['best_epoch']} "
            f"for the {sel_name}). Training took {plain['train_seconds'] / 60:.0f} and "
            f"{best['train_seconds'] / 60:.0f} minutes on CPU.")
    sub("Unsure answers and deployment")
    text(f"A prediction is marked 'not sure' when the top probability is below {ab['threshold']:.2f}. "
         "That value is the lowest cut-off at which accepted validation predictions reach 99% "
         "accuracy while at least half of the images are still answered. The trained network is "
         "exported to a NumPy file so that the demo needs no deep-learning library.")

    head("7. Testing and evaluation evidence")
    s.append(table([["Automated test", "What it confirms"],
                    ["Loader", "Unreadable files and repeated files are counted and skipped"],
                    ["Near-duplicate grouping", "Mirrored and rotated copies share a group; unrelated "
                     "images and other-class images do not"],
                    ["Split", "Train, validation and test are disjoint, cover all images, no group "
                     "crosses a split"],
                    ["NumPy export", "NumPy outputs match PyTorch for both architectures"],
                    ["Training run", "A short run writes the model, metrics and plots"],
                    ["Predictor and web app", "Valid image scored; junk bytes return an error"]],
                   widths=[4.2 * cm, 12.2 * cm]))
    text(f"The exported NumPy model, which the demo uses, scored {d['numpy_model_test_accuracy']:.4f} "
         f"on the test set, identical to the PyTorch model "
         f"({d['torch_model_test_accuracy']:.4f}).")
    s += figure(out / "app_screenshot.png", "Figure 4. Demo scoring a held-out test image.",
                max_height=8 * cm, width=9 * cm)

    head("8. Results and analysis")
    s.append(table([["Model", "Val. accuracy", "Test accuracy", "Test macro-F1", "Test loss"],
                    *[[n, f"{v['validation']['accuracy']:.3f}", f"{v['test']['accuracy']:.3f}",
                       f"{v['test']['macro_f1']:.3f}", f"{v['test']['loss']:.3f}"]
                      for n, v in m["models"].items()]]))
    text(f"The {sel_name} was selected on validation macro-F1. Its test accuracy of "
         f"{test_acc:.1%} has an approximate 95% interval of +/-{half:.1%} (normal approximation, "
         f"one seed, {n_test:,} images). The two networks differ in size as well as design, so the "
         "comparison does not show which design is better at equal size.")
    s += figure(out / "learning_curves.png",
                "Figure 5. Learning curves. Training accuracy is measured on augmented images; "
                "validation curves are noisy while the learning rate is high.")
    sub("Per-class results (selected model, test set)")
    s.append(table([["Class", "Precision", "Recall", "F1", "Images"],
                    *[[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1-score']:.3f}",
                       int(v["support"])] for k, v in m["per_class_test"].items()]]))
    s += [Spacer(1, 6)] + figure(out / "confusion_matrix.png", "Figure 6. Confusion matrix.",
                                max_height=9.5 * cm)
    sub("Error analysis")
    s.append(table([["True class", "Predicted as", "Count"],
                    *[[c["true"], c["predicted"], c["count"]] for c in d["top_confusions"]]]))
    text(f"There were {d['mistakes']} mistakes. The most frequent is between late blight on tomato "
         "and on potato, the same disease on two crops, followed by confusions among tomato "
         "early blight, late blight and target spot, which can look alike. Several of the most "
         "confident mistakes (Figure 7) show badly damaged leaves or leaves whose label is "
         "doubtful, for example a clean-looking leaf labelled late blight.")
    s += figure(out / "misclassified.png", "Figure 7. Test mistakes made with the highest confidence.",
                max_height=9 * cm)
    s += figure(out / "sample_predictions.png",
                "Figure 8. Random test images with true and predicted labels (green: correct).",
                max_height=8 * cm)
    sub("Robustness")
    rows = [["Change to the test images", "Accuracy", "Macro-F1"],
            ["None", f"{test_acc:.3f}", f"{best['test']['macro_f1']:.3f}"]]
    rows += [[k, f"{v['accuracy']:.3f}", f"{v['macro_f1']:.3f}"] for k, v in m["robustness"].items()]
    s.append(table(rows))
    text("Moderate brightness changes cost four to five points. Blur and mild noise are far more "
         "damaging, so photos from a phone camera in poor conditions are likely to do much worse "
         "than the headline result. The training augmentation did not include noise or blur.")
    sub("Unsure answers and similarity to training images")
    text(f"Answering only when confident covers {ab['test_coverage']:.1%} of test images with "
         f"{ab['test_accuracy_when_confident']:.1%} accuracy; the images marked 'not sure' are "
         f"correct {ab['test_accuracy_when_unsure']:.1%} of the time. However only "
         f"{ab['synthetic_non_leaf_rejected']:.0%} of 200 made-up non-leaf images (random noise and "
         "plain colours) were rejected, so the cut-off does not make the demo safe against "
         "pictures that are not leaves.")
    s.append(table([["Similarity to closest training image", "Test images", "Accuracy"],
                    *[[r["range"], r["images"], "-" if r["accuracy"] is None else f"{r['accuracy']:.3f}"]
                      for r in d["accuracy_by_similarity_to_closest_training_image"]]]))
    text("Accuracy does not rise for test images that resemble a training image, which gives no "
         "sign that near-copies inflate the score. No test image reaches 0.94 by construction, "
         "because such pairs were grouped together.")

    head("9. Challenges and limitations")
    bullets("A first duplicate detector based on a coarse image hash linked unrelated leaves into "
            "one group of 3,055 images, which would have distorted the split. It was replaced by "
            "thumbnail correlation restricted to the same class, with the cut-off chosen by "
            "looking at matched pairs.",
            "Grouping finds near-identical photos only. Several photos of one leaf from different "
            "angles may still sit in different splits, which could make the test result optimistic.",
            "All images are lab-style. No field photographs were evaluated.",
            "Fragile to noise and blur; the confidence cut-off does not reliably reject non-leaf "
            "inputs.",
            "Trained from scratch for 12 epochs at 96x96 pixels with fixed settings, one seed, no "
            "tuning, so results could improve with transfer learning and higher resolution.",
            "The two networks differ in size, and a comparison with a random, ungrouped split was "
            "not run.",
            "Some labels appear doubtful.")
    head("10. Conclusion and future scope")
    text(f"A small ResNet-style network trained from scratch separates the {len(classes)} classes "
         f"with {test_acc:.1%} test accuracy on clean PlantVillage photos, with leakage controls "
         "and an exported model that runs in a simple web demo. The evidence also shows the "
         "limits: weak robustness and no field validation. Future work: pretrained models, "
         "noise and blur augmentation, evaluation on field photos, a proper out-of-distribution "
         "check, probability calibration, and repeated runs with confidence intervals.")
    head("11. References")
    bullets("Hughes, D. P., &amp; Salathe, M. (2015). An open access repository of images on plant "
            "health to enable the development of mobile disease diagnostics. arXiv:1511.08060.",
            "Mohanty, S. P., Hughes, D. P., &amp; Salathe, M. (2016). Using deep learning for "
            "image-based plant disease detection. Frontiers in Plant Science, 7, 1419.",
            "emmarex. Plant Disease (PlantVillage) dataset. Kaggle. "
            "kaggle.com/datasets/emmarex/plantdisease",
            "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image "
            "recognition. CVPR.",
            "Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep "
            "learning library. NeurIPS.",
            "Loshchilov, I., &amp; Hutter, F. (2019). Decoupled weight decay regularization. ICLR.",
            "Smith, L. N., &amp; Topin, N. (2019). Super-convergence: very fast training of neural "
            "networks using large learning rates. SPIE.",
            "Szegedy, C. et al. (2016). Rethinking the Inception architecture for computer "
            "vision. CVPR.",
            "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12.")

    def number(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 1 * cm, str(doc.page))

    SimpleDocTemplate(target, pagesize=A4, topMargin=2 * cm, bottomMargin=1.8 * cm).build(
        s, onLaterPages=number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="[your name]")
    parser.add_argument("--repo", default="[GitHub repository link]")
    args = parser.parse_args()
    build(args.name, args.repo)
