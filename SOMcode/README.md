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
