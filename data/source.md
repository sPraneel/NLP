# Dataset source and attribution

Input posts in `airline_posts.csv` are authentic posts from the **Twitter US Airline Sentiment** dataset. The dataset was originally collected by CrowdFlower from Twitter in February 2015 and shared through CrowdFlower's Data for Everyone library. This project obtained the CSV mirror from the [Hugging Face dataset repository](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment).

The Hugging Face dataset card reports **CC BY-NC-SA 4.0**. This coursework sample is shared under the same license, with attribution to CrowdFlower and the Hugging Face mirror. Do not use it commercially. See the [license terms](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Sample construction

The source has 14,640 labeled posts about six U.S. airlines. This project selects 120 authentic United Airlines posts, stratified to include 40 source-labeled Negative, 40 Neutral, and 40 Positive posts. Selection is reproducible using Python's `random.Random(519)`. Text is not generated or paraphrased. The sample retains only post ID, original text, airline, original sentiment label, and creation timestamp; source usernames and location fields are not included.

The original sentiment label is kept as a reference for a separate agreement calculation. It is not sent to the LLM during post analysis. The stratified sample is balanced for coursework and is not representative of the original United tweet sentiment distribution.
