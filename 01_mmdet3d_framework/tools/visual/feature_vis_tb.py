# 修改mmcv/runner/hooks/logger/tensorboard.py#L59
def log(self, runner):
        def viz_input_hook(inst, inp, out):
            if (self.get_iter(runner) % 250) == 0:

                invTrans = transforms.Compose([ transforms.Normalize(mean = [ 0., 0., 0. ],
                                                     std = [ 1/58.395, 1/57.12, 1/57.375 ]),
                                transforms.Normalize(mean = [ -123.675, -116.28, -103.53 ],
                                                     std = [ 1., 1., 1. ]),
                               ])

                input_img = inp[0].detach().clone()
                input_img = invTrans(input_img)

                grid_img = utils.make_grid(input_img, nrow=1, normalize=True, value_range=(0, 255))
                plt.figure(figsize = (3, 1*out.shape[0]+2))
                plt.imshow(grid_img.detach().permute(1, 2, 0).cpu().numpy()[:, :, :], vmin=0, vmax=255, interpolation='nearest')
                plt.tight_layout()
                plt.axis('off')

                self.writer.add_figure(f"image/input", plt.gcf(), self.get_iter(runner))
        

        def viz_activation_hook(inst, inp, out, level):

            if (self.get_iter(runner) % 250) == 0:

                grid_img = utils.make_grid(out, nrow=1)
                grid_numpy = grid_img.detach().permute(1, 2, 0).cpu().numpy()

                plt.figure(figsize = (3, 1*out.shape[0]+2))

                averaged_attention = np.median(grid_numpy, keepdims=True, axis=2)
                plt.imshow(averaged_attention, vmin=0, vmax=1, cmap="jet", interpolation='nearest')

                plt.tight_layout()
                plt.axis('off')

                self.writer.add_figure(f"image/{level}_color_{repr(inst)}", plt.gcf(), self.get_iter(runner))

        # terrible hack to register the hook once
        if (self.get_iter(runner) == 100):
            runner.outputs.get('tensor_input_img').register_forward_hook(viz_input_hook)
            for i, layer in enumerate(runner.outputs.get('l_tensor_attention')):
                layer.register_forward_hook(partial(viz_activation_hook, level=i))
        


        for tag, val in tags.items():
            if isinstance(val, str):
                self.writer.add_text(tag, val, self.get_iter(runner))
            else:
                self.writer.add_scalar(tag, val, self.get_iter(runner))