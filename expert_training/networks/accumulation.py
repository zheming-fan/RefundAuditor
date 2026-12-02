class GradientAccumulator:

    def __init__(self, optimizer, scheduler, microbatch_size, accumulation_steps):
        if microbatch_size < 1 or accumulation_steps < 1:
            raise ValueError("Batch size and accumulation steps must be positive")
        self.optimizer, self.scheduler = optimizer, scheduler
        self.microbatch_size = microbatch_size
        self.accumulation_steps = accumulation_steps
        self.effective_batch_size = microbatch_size * accumulation_steps
        self.pending_steps = self.pending_images = 0
        self.optimizer_steps = self.partial_optimizer_steps = 0
        self.processed_images = self.last_update_images = 0
        self.optimizer.zero_grad()

    def backward(self, loss, batch_size):
        if not 1 <= batch_size <= self.microbatch_size:
            raise ValueError("Microbatch image count is outside the configured range")
        (loss * (batch_size / self.effective_batch_size)).backward()
        self.pending_steps += 1
        self.pending_images += batch_size
        self.processed_images += batch_size
        if self.pending_steps == self.accumulation_steps:
            return self.flush()
        return None

    def flush(self):
        if not self.pending_steps:
            return None
        image_count, step_count = self.pending_images, self.pending_steps
        scale = self.effective_batch_size / image_count
        if scale != 1.0:
            for group in self.optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.mul_(scale)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()
        self.optimizer_steps += 1
        partial = image_count < self.effective_batch_size
        self.partial_optimizer_steps += int(partial)
        self.last_update_images = image_count
        self.pending_steps = self.pending_images = 0
        return {"optimizer_step": self.optimizer_steps, "microbatches": step_count,
                "images": image_count, "partial": partial}

    def summary(self):
        return {"microbatch_size": self.microbatch_size,
                "accumulation_steps": self.accumulation_steps,
                "effective_batch_size": self.effective_batch_size,
                "partial_window_policy": "image_weighted_mean_flush_each_epoch",
                "optimizer_steps": self.optimizer_steps,
                "partial_optimizer_steps": self.partial_optimizer_steps,
                "processed_images": self.processed_images,
                "last_update_images": self.last_update_images,
                "pending_microbatches": self.pending_steps,
                "pending_images": self.pending_images}
