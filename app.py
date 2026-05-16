import warnings
warnings.filterwarnings("ignore")

from flask import Flask, render_template, request
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from sentence_transformers import SentenceTransformer
import joblib
import cv2
import matplotlib.pyplot as plt
from lime import lime_image
from lime.lime_text import LimeTextExplainer
from skimage.segmentation import mark_boundaries
import uuid

app = Flask(__name__)

# ================= CONFIG =================
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

UPLOAD_FOLDER = "static/uploads"
XAI_FOLDER = "static/xai"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(XAI_FOLDER, exist_ok=True)

# ================= LOAD MODELS =================
# MRI_model = tf.keras.models.load_model("models/Brain_Tumor_MRI_Model.keras", compile=False)
MRI_model = tf.keras.models.load_model("models/Best_Xception_Brain_Tumor_Model.keras", compile=False)
CT_model1 = tf.keras.models.load_model("models/Brain_Tumor_CT_Model1.keras", compile=False)
CT_model2 = tf.keras.models.load_model("models/Brain_Tumor_CT_Model2.keras", compile=False)

MRI_model.trainable = True
CT_model1.trainable = True
CT_model2.trainable = True

MRI_model.compile()
CT_model1.compile()
CT_model2.compile()

svm = joblib.load("models/Text_model/svm_model.pkl")
label_encoder = joblib.load("models/Text_model/label_encoder.pkl")
text_model = SentenceTransformer("models/Text_model/clinical_sbert_model")

# ================= MRI PREDICTION =================
def predict_mri(image_path):

    img = image.load_img(image_path, target_size=(299, 299))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = MRI_model.predict(img_array)
    probs = predictions[0]

    predicted_class = CLASS_NAMES[np.argmax(probs)]
    confidence = round(np.max(probs) * 100, 2)

    return predicted_class, confidence


# ================= CT PREDICTION =================
def predict_ct(image_path):

    img = image.load_img(image_path, target_size=(300, 300))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prob1 = CT_model1.predict(img_array)[0][0]
    prob2 = CT_model2.predict(img_array)[0][0]

    final_prob = (prob1 + prob2) / 2

    if final_prob >= 0.5:
        prediction = "Tumor Detected"
    else:
        prediction = "No Tumor"

    confidence = round(final_prob * 100, 2)

    return prediction, confidence


# ================= TEXT PREDICTION =================
def predict_text(text):

    embedding = text_model.encode([text], normalize_embeddings=True)
    probs = svm.predict_proba(embedding)[0]
    pred_index = probs.argmax()

    class_name = label_encoder.inverse_transform([pred_index])[0]
    confidence = round(probs[pred_index] * 100, 2)

    return class_name, confidence


# =================================================================== GRAD-CAM =================
def generate_gradcam(model, image_path, target_size=(299, 299),
                              layer_name="block14_sepconv2_act"):

    # Load image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, target_size)

    img_array = img_resized.astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Create grad model
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        # If model output is a list, take first element
        if isinstance(preds, list):
            preds = preds[0]
        
        class_index = tf.argmax(preds[0])
        loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        raise ValueError("Gradients are None. Check model connectivity.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)

    if heatmap.max() != 0:
        heatmap /= heatmap.max()

    # Resize heatmap
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    # Overlay
    cam = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_HOT)
    cam = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img, 0.6, cam, 0.4, 0)

    # Save image
    filename = f"xception_gradcam_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(XAI_FOLDER, filename)
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return filename

# ========================================================================= LIME IMAGE =================
def generate_lime_image(model, image_path, target_size):

    explainer = lime_image.LimeImageExplainer()

    img = image.load_img(image_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0

    explanation = explainer.explain_instance(
        img_array.astype('double'),
        model.predict,
        top_labels=1,
        hide_color=0,
        num_samples=1000
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    lime_img = mark_boundaries(temp / 255.0, mask)

    filename = f"lime_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(XAI_FOLDER, filename)
    plt.imsave(save_path, lime_img)

    return filename


# ================= LIME TEXT =================
def generate_lime_text(text):

    class_names = list(label_encoder.classes_)
    explainer = LimeTextExplainer(class_names=class_names)

    def predict_proba(texts):
        embeddings = text_model.encode(texts, normalize_embeddings=True)
        return svm.predict_proba(embeddings)

    explanation = explainer.explain_instance(
        text,
        predict_proba,
        num_features=10
    )

    filename = f"text_lime_{uuid.uuid4().hex}.html"
    save_path = os.path.join(XAI_FOLDER, filename)
    explanation.save_to_file(save_path)

    return filename


# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/input")
def input_page():
    return render_template("input.html")


@app.route("/prediction", methods=["POST"])
def prediction():

    name = request.form["name"]
    age = request.form["age"]
    gender = request.form["gender"]

    mri = request.files["mri"]
    ct = request.files["ct"]
    report = request.form["report"]

    mri_path = os.path.join(UPLOAD_FOLDER, mri.filename)
    ct_path = os.path.join(UPLOAD_FOLDER, ct.filename)

    mri.save(mri_path)
    ct.save(ct_path)

    # Predictions
    mri_prediction, mri_conf = predict_mri(mri_path)
    ct_prediction, ct_conf = predict_ct(ct_path)
    report_prediction, report_conf = predict_text(report)

    # ================= XAI =================
    # mri_gradcam = generate_gradcam(MRI_model, mri_path, (299, 299))
    # mri_gradcam = "mri_gradcam.jpg"
    mri_gradcam = generate_gradcam(
        MRI_model,
        mri_path,
        target_size=(299, 299),
        layer_name="block14_sepconv2_act"
    )

    # mri_lime = generate_lime_image(MRI_model, mri_path, (299, 299))

    # ct_gradcam = generate_gradcam(CT_model1, ct_path, (300, 300))
    # ct_gradcam = "ct_gradcam.jpg"
    ct_gradcam = generate_gradcam(
        MRI_model,
        ct_path,
        target_size=(299, 299),  
        layer_name="block14_sepconv2_act"
    )

    # ct_lime = generate_lime_image(CT_model1, ct_path, (300, 300))

    report_lime = generate_lime_text(report)

    return render_template("result.html",
                           name=name,
                           age=age,
                           gender=gender,
                           report=report,
                           mri_filename=mri.filename,
                           ct_filename=ct.filename,
                           mri_prediction=mri_prediction,
                           ct_prediction=ct_prediction,
                           report_prediction=report_prediction,
                           mri_gradcam=mri_gradcam,
                           ct_gradcam=ct_gradcam,
                           report_lime=report_lime)


if __name__ == "__main__":
    app.run(debug=True)
