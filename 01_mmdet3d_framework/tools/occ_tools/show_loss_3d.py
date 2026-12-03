import matplotlib.pyplot as plt

with open("weights/3d/train_backbone_coarse/20240304_144042/20240304_144042.log", 'r') as fp:
    lines = fp.readlines()

loss = []
loss_fine = []
for line in lines:
    if "occ_coarse_loss" in line:
        # import pdb; pdb.set_trace()
        line_split = line.strip().split("  ")
        
        loss_float = float(line_split[-2].split(":")[-1].strip())
        loss_fine_float = float(line_split[-1].split(":")[-1].strip())
        
        loss.append(loss_float)
        loss_fine.append(loss_fine_float)

x = list(range(len(loss)))

plt.figure()
plt.plot(x, loss, color='r', label='loss_train_backbone')
plt.show()
# plt.plot(x, loss_fine, color='b', label='loss_fine_train_backbone')


# with open("weights/3d/20240229_094154/20240229_094154.log", 'r') as fp:
#     lines = fp.readlines()

# loss = []
# loss_fine = []
# for line in lines:
#     if "occ_fine_loss" in line:
#         # import pdb; pdb.set_trace()
#         line_split = line.strip().split("  ")
        
#         loss_float = float(line_split[-3].split(":")[-1].strip())
#         loss_fine_float = float(line_split[-1].split(":")[-1].strip())
        
#         loss.append(loss_float)
#         loss_fine.append(loss_fine_float)

# x = list(range(len(loss)))

# plt.plot(x, loss, label='loss')
# # plt.plot(x, loss_fine, label='loss_fine')
# plt.xlabel("iter")
# plt.ylabel("loss")
# plt.legend()
# plt.show()