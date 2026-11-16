from flask import Flask, render_template, request

# Import the summarizer function from our backend file
from text_summarization import summarize_text

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    # Default values sent to the template (used on the first page load)
    input_text = ""
    summary = ""
    error = ""

    if request.method == "POST":
        # Get the text typed by the user in the form
        input_text = request.form.get("text", "")

        # Handle empty input (nothing typed or only spaces)
        if not input_text.strip():
            error = "Please enter some text to summarize."
        else:
            # Generate a 3-sentence summary
            summary = summarize_text(input_text, num_sentences=3)

    # input_text is sent back so the textarea keeps the user's original text
    return render_template(
        "index.html",
        input_text=input_text,
        summary=summary,
        error=error,
    )


if __name__ == "__main__":
    # debug=True auto-reloads the server when code changes (use only while developing)
    app.run(debug=True)