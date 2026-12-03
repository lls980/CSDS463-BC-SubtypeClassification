This README contains python file descriptions of its purpose in this project (for at least the FPN-MIL portion).
For the Breast Cancer Classification portion, please view the SETUP.md file in the Breast Cancer Classification Folder

**prepare_inbreast.py:**

This file converted the ground truth contours of the lesions to bounding boxes, as compatible with the FPN-MIL models. 
The maximum and minimum points along the vertical and horizontal axes, totaling to four points, were used to draw the boxes.

**evaluate_inbreast.py**

This file just takes the converted mammograms, and feeds them directly into the FPN-AbMIL and the FPN-SetTrans, depending on the 
--lesion calcification or --lesion mass, it will call the model with the corresponding "optimized" parameters as per the paper.
This will output the numerical heatmaps and generate the heatmap overlays.

**roi_eval_save_heatmap.py**

This file is the exact same file as *roi_eval.py* from the FPN-MIL authors' GitHub (https://github.com/marianamourao-37/Multi-scale-Attention-based-MIL/blob/main/MIL/roi_eval.py)
with the exception of there being an extra chunk of code just calling and saving the numerical heatmap object.

**run_frozen.py**

This just evaluates the models with all the gradients frozen / turned off, setting the model to evaluation mode.

