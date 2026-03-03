
#Task 1 — Generate and Inspect the Dataimport numpy as np
import numpy as np
np.random.seed(42)

# Generate scores (5 students, 4 subjects)
scores = np.random.randint(50, 101, (5, 4))
print("Scores:\n", scores) 

#Score of 3rd student in 2nd subject
print("Score of 3rd student - 2nd subject: \n" , scores[2, 1])
#All scores of the last 2 students (all subjects)
print("All scores of the last 2 students: \n",scores[-2:])
#All scores for the first 3 students in subjects 2 and 3 only
print("All scores for the first 3 students in subjects 2 and 3 only: \n",scores[:3, 1:3])


#Task 2 — Analyze with Broadcasting

#Compute the column-wise mean
col_mean = np.round(scores.mean(axis=0), 2)
print("column-wise mean: \n",col_mean)
#Add a curve to the scores using BroadCasting
curve = np.array([5, 3, 7, 2])

curved_scores = scores + curve

# Ensure max score does not exceed 100
curved_scores = np.clip(curved_scores, None, 100)

print("Curved Scores: \n",curved_scores)
#Compute the row-wise max of curved_scores
row_max = curved_scores.max(axis=1)
print("Row-wise max of curved_scores: \n",row_max)

#Task 3 — Normalize and Identify Using curved_scores from Task 2:

#Normalize each student's scores to a 0–1 scale using min-max normalization per row:
row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)

normalized = (curved_scores - row_min) / (row_max - row_min)

print("Normaized score: \n",normalized)
#Find index of single highest value
max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("max_index: \n",max_index)
 #Extract all curved scores strictly above 90
high_scores = curved_scores[curved_scores > 90]
print("high_score: \n",high_scores)
