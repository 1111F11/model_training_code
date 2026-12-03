import numpy as np
import matplotlib.pyplot as plt 

grid_img = 0.5 * np.ones((20,50,1))
grid_img = np.repeat(grid_img, 3, axis=2)
plt.figure(figsize = (3, 1+2))
plt.imshow(grid_img, vmin=0, vmax=1, interpolation='nearest')
# plt.show()
plt.tight_layout()
plt.axis('off')
plt.savefig(fname='show.png')


