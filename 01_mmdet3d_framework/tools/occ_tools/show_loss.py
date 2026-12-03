import matplotlib.pyplot as plt

with open("20240412_003559.log", 'r') as fp:
    lines = fp.readlines()

loss = []
loss_fine = []
loss_height = []
loss_coarse = []
for line in lines:
    if "occ_fine_class_loss" in line:
        line_split = line.strip().split("  ")
        loss_float = float(line_split[-4].split(":")[-1].strip())
        loss_fine_float = float(line_split[-2].split(":")[-1].strip())
        loss_height_float = float(line_split[-1].split(":")[-1].strip())
        loss_coarse_float = float(line_split[-3].split(":")[-1].strip())
        
        loss.append(loss_float)
        loss_fine.append(loss_fine_float)
        loss_height.append(loss_height_float)
        loss_coarse.append(loss_coarse_float)

x = list(range(len(loss)))

plt.figure()
plt.plot(x, loss, color='r', label='loss')
plt.plot(x, loss_fine, color='b', label='loss_fine')
plt.plot(x, loss_height, color='g', label='loss_height')
plt.plot(x, loss_coarse, color='y', label='loss_coarse')
plt.xlabel("iter")
plt.ylabel("loss")
plt.legend()
plt.show()