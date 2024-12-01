# Task: Extract handwritten digits from row table

When extracting information from a scanned form one regularly encounters tabular rows where each table cell contains a single character. For example, in a university class, scanned quizzes from a university class might contain a row of cell where the student writes their university ID. Here is an example of how that could look like:
<img width="1075" alt="quiz_jeff" src="https://github.com/user-attachments/assets/34fc0a2a-846e-4db0-8286-a533ecca1a32">

In a standard OCR pipeline one would
- first apply a detection pipeline to find the location of each digit, 
- preprocess each digit,
- and finally apply a recognition model to extract probabilities on each digit.

In the [Instructor Pilot](https://github.com/IonMich/instructor_pilot) Github project, this is exactly the approach that we follow to digitize student quiz submissions in order to grade them and upload them to Canvas LMS. All the details of how this is implemented using OpenCV and a version of MNIST can be found [here](https://github.com/IonMich/instructor_pilot/wiki/How-does-the-ID-recognition-work%3F). With all the optimizations, this pipeline runs on dozens of documents in about 1 second, which allows for a user-friendly experience.

On the plus side, this method can be easily adapted for an arbitrary number of digits, or to include alphanumeric handwritten characters. However, it does not generalize easily to arbitrary table formatting (e.g. arbitrary cell borders), or to non-tabular information extraction.

With the advent of capable vision-capable LLMs there is now a possibility to perform similar information extraction from scanned documents without the painstaking OpenCV preprocessing and without the need for a recognition CNN model specifically trained on the task at hand. See more in the Motivation section of the README.

# LLM pipeline

The creation of the pipeline is not yet fully optimized. We use the Ollama API, as it is one of the few transformer LLM implementations that support the LLama-3.2 11B Vision model (as of November 2024) - one of the most capable open-source models. We use a lower than default `top_k` parameter (10 instead of 40), in order to reduce creativity. We keep the temperature at 1 in order to do multi-shot inference, although this choice should be further tested. We enforce a JSON format in the output, but we don't yet enforce a specific JSON schema. We base our pipeline on the hypothesis that the frequency of appearance of a response should be a good proxy of each accuracy. We perform multi-shot inference, with 150 generated sampled outputs per image and we use these to construct the digit frequencies at each position. The system message explains the format of the table and the user message contains only the image.

# Comparison of Probability Calibration

Below are the results when we compare the top-k accuracy at a digit level (256 10-way multi-class inferences of digits 0-9) for the 32 pages containing IDs. Additionally, we show the percentage of IDs confidently detected. We define as a confident detection one where `log(Prob[ID == correct_ID]) = 3 - ID_length`, i.e. the combined inferred probability of the `ID_length`-digit ID is `10**3` times greater than the random probability of `10**{-ID_length}`.
|              | OpenCV+CNN   | Llama3.2-Vision 11B   |
|:-------------|:-------------|:----------------------|
| top1_correct | 85.16%       | 93.36%                |
| top2_correct | 90.62%       | 96.48%                |
| top3_correct | 94.14%       | 98.44%                |
| IDs detect   | 90.62%       | 100.00%               |
| Runtime      | ~ 1 second   | ~ 5 hours             |



A good practical introduction to probability calibration can be found in the scikit-learn documentation, [here](https://scikit-learn.org/1.5/modules/calibration.html).

[[https://github.com/IonMich/batch-doc-vqa/blob/main/tests/output/public/calibration_curves.png]]

Due to the small number of examples in the dataset, there is significant variance in each histogram point in the calibration curve. We see that the OpenCV+CNN pipeline has better calibration, i.e. it is closer to the `x=y` diagonal compared to the Llama-3.2 pipeline. In the following histograms we also see that the OpenCV+CNN pipeline performs more confident predictions, i.e. the peak near `prob=1` is stronger.

[[https://github.com/IonMich/batch-doc-vqa/blob/main/tests/output/public/max_prob_hist_opencv-cnn.png]]

[[https://github.com/IonMich/batch-doc-vqa/blob/main/tests/output/public/max_prob_hist_llama3.2-vision.png]]

# Issues and possible improvements

The main issue currently of the LLM pipeline is that it is many orders of magnitude slower than the OpenCV+CNN pipeline. While extracting the probabilities with OpenCV+CNN takes approximately 0.01-0.1 seconds per document on an M2 MacBook with 16GB of memory, performing multi-shot learning with N=150 takes approximately 10 minutes per document (about 4 seconds per sampled output, plus 1-2 minutes initially to process the image). By enforcing a JSON schema it might be possible to extract the inferred probabilities for each digit position from a single output, and avoid multi-shot inference all together. It might also be possible to reduce the cost of inference by cropping or reducing the resolution of the image (currently set to 300 dpi). Additionally, without an enforced response format, a non-negligible percentage of the outputs have to be discarded, e.g. because they are an empty string or non-numeric.

It is also a bit unclear how exactly Ollama calculates stores/reuses/caches the KV cache. Since the chat history is not added to the chat context, one would expect naively that the inference cost would be identical for all sampled outputs. Instead there is a noticeable warmup time for each image, which implies that the processed prompt+image remains in the KV cache until the end of multi-shot inference for each image.

Probably it is also beneficial to switch from the Ollama Python API to the [Ollama OpenAI-compatible API](https://github.com/ollama/ollama/blob/main/docs/openai.md), so that we can compare our results with more capable closed-source models.