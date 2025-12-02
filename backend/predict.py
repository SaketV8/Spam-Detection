import joblib
import numpy as np

from utils import preprocess_text
import sys

# Load the saved model and vectorizer
try:
    # model = joblib.load('../models/spam_model.joblib')
    # vectorizer = joblib.load('../models/tfidf_vectorizer.joblib')
    model = joblib.load('./models/spam_model.joblib')
    vectorizer = joblib.load('./models/tfidf_vectorizer.joblib')
    print("Model and vectorizer loaded successfully.")
except FileNotFoundError:
    print("Error: Model or vectorizer files not found.")
    print("Please run 'train.py' first to create these files.")
    sys.exit()


def detect_spam(message):
    """
    Detects if a given message is spam or ham using the loaded model.
    """
    # 1. Preprocess
    processed_message = preprocess_text(message)

    # 2. Vectorize
    message_vector = vectorizer.transform([processed_message])

    # 3. Predict
    prediction = model.predict(message_vector)

    # 4. Return result
    if prediction[0] == 1:
        return "spam"
    else:
        return "ham"
    # if prediction[0] == 1:
    #         return "This is SPAM."
    #     else:
    #         return "This is Not Spam (Ham)."

 # ===========================================================================================
 # ===========================================================================================

def detect_spam_with_cofidence(message):

    """
    Detects if a given message is spam or ham using the loaded model.
    """
    # 1. Preprocess
    processed_message = preprocess_text(message)

    # 2. Vectorize
    message_vector = vectorizer.transform([processed_message])

    # 3. Predict
    # prediction = model.predict(message_vector)

    # 3. Predict Probability
    # This returns an array like [[P(ham), P(spam)]]
    probabilities = model.predict_proba(message_vector)[0]

    # The prediction is the class with the highest probability
    # Assuming 'ham' is class 0 and 'spam' is class 1 (standard for binary classification)

    # Get the predicted class index (0 for ham, 1 for spam)
    predicted_class_index = np.argmax(probabilities)

    # Get the confidence (the probability of the predicted class)
    confidence = probabilities[predicted_class_index] * 100  # Convert to percentage

    # Get the class label
    result = "spam" if predicted_class_index == 1 else "ham"

    # 4. Return result and confidence
    return result, confidence


# This makes the file runnable from the command line
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Read message from command line argument
        message_from_cli = " ".join(sys.argv[1:])
        result = detect_spam(message_from_cli)
        print(f"Message: '{message_from_cli}'")
        print(f"Prediction: {result}")
    else:
        # Interactive loop
        print("\n--- Spam Detector (Interactive) ---")
        print("Enter a message to check (Type 'exit' to quit):")
        while True:
            user_input = input("> ")
            if user_input.lower() == 'exit':
                break

            result = detect_spam(user_input)
            print(f"Prediction: {result}\n")