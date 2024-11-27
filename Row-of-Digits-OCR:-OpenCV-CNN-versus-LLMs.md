# Task: Extract handwritten digits from row table

When extracting information from a scanned form one regularly encounters tabular rows where each table cell contains a single character. For example, in a university class, scanned quizzes from a university class might contain a row of cell where the student writes their university ID. Here is an example of how that could look like:

In a standard OCR pipeline one would
- first apply a detection pipeline to find the location of each digit, 
- preprocess each digit,
- and finally apply a recognition model to extract probabilities on each digit.

In the [Instructor Pilot](https://github.com/IonMich/instructor_pilot) Github project, this is exactly the approach that we follow to digitize student quiz submissions in order to grade them and upload them to Canvas LMS. All the details of how this is implemented using OpenCV and a version of MNIST can be found [here](https://github.com/IonMich/instructor_pilot/wiki/How-does-the-ID-recognition-work%3F). With all the optimizations, this pipeline runs on dozens of documents in about 1 second, which allows for a user-friendly experience.

On the plus side, this method can be easily adapted for an arbitrary number of digits, or to include alphanumeric handwritten characters. However, it does not generalize easily to arbitrary table formatting (e.g. arbitrary cell borders), or to non-tabular information extraction.

With the advent of capable vision-capable LLMs there is now a possibility to perform similar information extraction from scanned documents without the painstaking OpenCV preprocessing and without the need for a recognition CNN model specifically trained on the task at hand. See more in the Motivation section of the README.

# LLM pipeline

The creation of the pipeline is not yet fully optimized. We use the Ollama API, as it is one of the few transformer LLM implementations that support the LLama-3.2 11B Vision model (as of November 2024) - one of the most capable open-source models. We use a lower than default `top_k` parameter (10 instead of 40), in order to reduce creativity. We keep the temperature at 1 in order to do multi-shot inference, although this choice should be further tested. We enforce a JSON format in the output, but we don't yet enforce a specific JSON schema. We base our pipeline on the hypothesis that the frequency of appearance of a response should be a good proxy of each accuracy.

# Comparison of Probability Calibration

# Issues 

