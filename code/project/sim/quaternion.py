import numpy as np

class quaternion:
    def __init__(self, w, x, y, z) -> None:
        self.w = w
        self.x = x
        self.y = y
        self.z = z

    def __iter__(self):
        return [self.w, self.x, self.y, self.z]

    def inv(self):
        """
        Returns the inverse of the quaternion
        """
        adj = self.adj()
        return adj / np.linalg.norm(self.q)

    def adj(self):
        """
        Returns the adjunct of the equaternion
        """
        return [self.w, -self.x, -self.y, -self.z]
