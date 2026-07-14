import joblib

# Load the trained model
model = joblib.load("model.pkl")

print("=== Document Classifier ===")
print("Type 'exit' to quit.\n")

while True:
    text = input("Enter a sentence: ")

    if text.lower() == "exit":
        print("Goodbye!")
        break

    prediction = model.predict([text])

    print(f"Predicted Category: {prediction[0]}\n")