
import math



class Value():

    def __init__(self,data, _children=(), _op='',label='',requires_grad=True):
        self.data = data
        # the gradient of the loss with respect to this value, i.e. dL/dself
        self.grad = 0.0

        # The backward function represents the local derivatives of the operation that produced output with respect to its inputs. 
        # It is a function that computes the gradients of the inputs based on the gradient of the output.
        self._backward = lambda: None
        # A Python set is an unordered collection. Its iteration order is not guaranteed to remain the same across program executions.
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self.requires_grad = requires_grad
        self._topo = []
        
    def __repr__(self):
        if self.requires_grad:
            return f"Value({self.label} | data {self.data} | grad {self.grad})"
        else:
            return f"Value({self.label} | data {self.data})"
    

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other, requires_grad=False) # if the value is a constant, we don't need to compute its gradient, so we set requires_grad=False
        out = Value(self.data  + other.data,_children=(self,other), _op='+')
        
        def _backward():
            # compute the (local) gradient of the output with respect to each input
            # grad = d(L)/d(self) = d(L)/d(out) * d(out)/d(self) = out.grad * 1.0
            # and we accumulate the gradient into self.grad and other.grad
            if self.requires_grad:
                self.grad += out.grad * 1.0
            if other.requires_grad:
                other.grad += out.grad * 1.0
        # During backpropagation, we need to execute this function when we reach the output node c, because c.grad contains the upstream gradient.
        out._backward = _backward
        
        return out
    
    def __radd__(self, other):
        return self + other
    
    def __neg__(self): # -self
        return self * -1
    
    def __sub__(self, other): # self - other
        return self + (-other)
    
    def __rsub__(self, other): # other - self
        return other + (-self)
    
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other,requires_grad=False) # if the value is a constant, we don't need to compute its gradient, so we set requires_grad=False
        out = Value(self.data * other.data,_children=(self,other), _op='*')
        def _backward():
            if self.requires_grad:
                self.grad += other.data * out.grad
            if other.requires_grad:
                other.grad += self.data * out.grad  
        out._backward = _backward
        return out
    
    def __rmul__(self, other):
        return self * other 
    
    def __truediv__(self, other):# self / other
        return self * other**-1
    
    def __rtruediv__(self, other):# other / self
        return other * self**-1
    
    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** other,_children=(self,), _op=f'**{other}')
        
        def _backward():
            # For your current implementation, the exponent is a constant, so you only need to calculate the derivative with respect to the base:
            if self.requires_grad:
                self.grad += (other * self.data ** (other-1)) * out.grad
     
        out._backward = _backward

        return out
    

    
    
    def tanh(self):
        x = self.data
        t = (math.exp(2*x)-1)/(math.exp(2*x)+1)
        out = Value(t,_children=(self,), _op='tanh')
        
        def _backward():
            if self.requires_grad:
                self.grad += (1-t**2) * out.grad
        out._backward = _backward

        return out
    

    
    
    def exp(self):
        x = self.data
        out = Value(math.exp(x),_children=(self,), _op='exp')
        
        def _backward():
            if self.requires_grad:
                self.grad += out.data * out.grad
        out._backward = _backward

        return out
    
    def backward(self):
        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self._topo = topo
        
        self.grad = 1.0
        
        for node in reversed(self._topo):
            node._backward()
            
    
if __name__ == "__main__":
    # inputs x1,x2
    x1 = Value(2.0, label='x1')
    x2 = Value(0.0, label='x2')
    # weights w1,w2
    w1 = Value(-3.0, label='w1')
    w2 = Value(1.0, label='w2')
    # bias of the neuron
    b = Value(6.8813735870195432, label='b')
    # x1*w1 + x2*w2 + b
    x1w1 = x1*w1; x1w1.label = 'x1*w1'
    x2w2 = x2*w2; x2w2.label = 'x2*w2'
    x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1*w1 + x2*w2'
    n = x1w1x2w2+ b ; n.label = 'n'
    o = n.tanh(); o.label = 'o'
    
    o.backward()
    print("topo order of nodes in the computation graph:")
    for node in o._topo:
        print(node)
    print(f"{'*'*10}grad")
    print(f"w2.grad: {w2.grad}")
    print(f"x2.grad: {x2.grad}")