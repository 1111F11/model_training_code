class AlternateTraining:
    def __init__(self, train_object_head=True, train_lane_head=True, train_seg_head=True):
        self.task_train = {
            "object": train_object_head,
            "lane": train_lane_head,
            "occ": train_seg_head,
        }
        self.task_set = set()

    def check_inputs(self, task_list):
        self.task_set = set(task_list)
        assert len(self.task_set) == 1
        if not self.task_set:
            self.task_set = {'object', 'lane', 'occ'}
      
    def train_object(self):
        return 'object' in self.task_set and self.task_train["object"]

    def train_lane(self):
        return 'lane' in self.task_set and self.task_train["lane"]

    def train_seg(self):
        return 'occ' in self.task_set and self.task_train['occ']