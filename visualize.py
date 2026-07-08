
import graphviz
import numpy as np
from my_ml_lib.nn.autograd import Value


# ---------- Local graph traversal ----------
def get_all_nodes_and_edges(root_node: "Value"):
    """
    DFS from root_node to collect:
      nodes: set[Value], edges: set[(parent, child)]
    """
    nodes, edges, visited = set(), set(), set()
    # Define the recursive DFS helper function
    def build(v: "Value"):
        # Base case: If we've seen this node, stop.
        if v in visited:
            return
        visited.add(v)
        nodes.add(v)
        # Recursive step: Visit all parents of the current node
        # getattr is used to safely get _prev, defaulting to [] if it doesn't exist
        for parent in getattr(v, "_prev", []):
            edges.add((parent, v))  # parent -> child
            build(parent)
    # Start the traversal from the final output node
    build(root_node)
    return nodes, edges


# ---------- Graph Drawing Function ----------
def draw_dot(root_node: "Value", format: str = 'svg', rankdir: str = 'LR'):
    """
    Build a Graphviz Digraph for the computation graph rooted at root_node.

    Args:
        root_node: final Value (e.g., loss)
        format: 'svg' or 'png' (etc.)
        rankdir: 'LR' (left-to-right) or 'TB' (top-to-bottom)

    Returns:
        graphviz.Digraph
    """
    assert rankdir in ('LR', 'TB')
    # Get all nodes and edges from the graph
    nodes, edges = get_all_nodes_and_edges(root_node)

    dot = graphviz.Digraph(format=format, graph_attr={'rankdir': rankdir})

    # Create Value + Op nodes
    for n in nodes:
        uid = str(id(n))  # unique id

        # --- Format data and grad safely (no _fmt_scalar) ---
        if isinstance(n.data, np.ndarray) and n.data.ndim > 0:
            data_str = f"shape={n.data.shape}"
        else:
            try:
                # Try to format as a scalar float
                data_str = f"{np.asarray(n.data).item():.4f}"
            except Exception:
                # Fallback to simple string
                data_str = str(n.data)
        # Do the same for the gradient
        if isinstance(n.grad, np.ndarray) and n.grad.ndim > 0:
            grad_str = f"shape={n.grad.shape}"
        else:
            try:
                grad_str = f"{np.asarray(n.grad).item():.4f}"
            except Exception:
                grad_str = str(n.grad)

        label_str = f" | {getattr(n, 'label', '')}" if getattr(n, 'label', '') else ""
        node_label = f"{{ data {data_str} | grad {grad_str}{label_str} }}"

        # Value node: rectangle
        dot.node(name=uid, label=node_label, shape='record', style='filled', fillcolor='lightyellow')

        # If produced by an op, add op node
        op = getattr(n, '_op', '')
        if op:
            op_uid = uid + op  # unique id per op-node
            dot.node(name=op_uid, label=op, shape='circle', style='filled', fillcolor='lightblue')
            dot.edge(op_uid, uid)  # op -> value

    # Connect parents to the child's op node
    for parent, child in edges:
        parent_uid = str(id(parent))
        child_op = getattr(child, '_op', '')
        if child_op:
            child_op_uid = str(id(child)) + child_op
            dot.edge(parent_uid, child_op_uid)

    return dot


# ---------- Example Usage ----------
if __name__ == '__main__':
    print("\n--- Visualization Example ---")
    # Tiny forward pass to include matmul + ReLU + sum:
    # y = ReLU(x @ W + b); loss = sum(y)

    x = Value(np.array([[1.0, -2.0]]), label='x')           
    W = Value(np.array([[0.5, -1.0, 2.0],                   
                        [1.5,  0.3, -0.7]]), label='W')
    b = Value(np.zeros((1, 3)), label='b')                  

    z = (x @ W) + b; z.label = 'z'                           # matmul + add
    y = z.relu(); y.label = 'y'                              # activation
    loss = y.sum(); loss.label = 'loss'                      # reduction
    loss.backward()

    print("Generating computation graph")
    dot_graph = draw_dot(loss, format='png', rankdir='LR')

    try:
        output_filename = 'example_computation_graph'
        dot_graph.render(output_filename, view=False)
        print(f"Graph saved as {output_filename}.png")
    except graphviz.backend.execute.ExecutableNotFound:
        print("\n--- Graphviz Error ---")
    except Exception as e:
        print(f"An error occurred during graph rendering: {e}")
