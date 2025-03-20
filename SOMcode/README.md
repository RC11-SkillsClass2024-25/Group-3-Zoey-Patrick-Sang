### DATASETS
--- 
340 mythology books from Project Gutenberg

Processed into a list of 1376055 lists of sentences that are tokenized into words

(In short: 1376055 sentences in total)

After w2v:

65409 words in 50 dimensions


#### CODE EXLANATION
--- 
-Reduced preprocessing the input of our w2v model, shown in folder: SOMcode/preprocess_train_w2v

-Tried 2 ways of training SOM:

	1. Keep updating the weight and BMU
 
	2. Compute BMU after training SOM
 
		-Normalizing the input vector
  
		-Without normalizing input the vector

		*I couldn't tell the difference by eye.

	*Method 1 should be more accurate? But it didn't present better outcome I feel like.

-Tried combining our specific small library w2v with a large and general library w2v by applying adaptive weight based on the cosine similarity between vectors from these two libraries of the same word.

	-The large one: w2v based on Google News
 
	-The small one: w2v based on 340 mythology books from Project Gutenberg (Later we might use even smaller and more specific library)

	*CHALLENGE: it took too long time to train the new model, which haven't been finished yet.


 #### QUESTIONS
--- 

1. Can SOM be trained on GPU? It's too slow to train with only epoch=10 and very small size. In future we need a vary large size.

2. Two different ways of training SOM, separately using the epoch and the num_iteration. What's the meaning and difference of them...

3. Combining w2v model and their vectors. Is it right to create a new model that initialized with the new-combined vocabulary and their vectors?

4. How clean should the library dataset be...(right now there are a lot of meaningless number's in our w2v)

5. There were more but I have no time to write down now...

