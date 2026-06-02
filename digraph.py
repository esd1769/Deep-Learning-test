from graphviz import Digraph  # Import the Digraph tool from graphviz to draw directed charts (boxes and arrows)

def trace(root):  # Define a function named 'trace' that takes 'root' (the final output variable) as its starting point
    # builds a set of all nodes and edges in a graph
    nodes, edges = set(), set()  # Create two empty sets; 'nodes' holds unique data boxes, 'edges' holds unique connecting arrows
    def build(v):  # Define an inner helper function 'build' that takes a specific variable 'v'
        if v not in nodes:  # Check if we haven't processed this variable yet to avoid infinite loops
            nodes.add(v)  # Add this new variable to our set of unique nodes
            for child in v._prev:  # Loop through all the parent variables ('_prev') that were used to calculate 'v'
                edges.add((child, v))  # Save a connection tuple showing an arrow should go from 'child' to 'v'
                build(child)  # Recursively call 'build' on the child to trace its history back even further
    build(root)  # Kickstart the tracking process by calling 'build' on our final 'root' variable
    return nodes, edges  # Return the complete collections of discovered nodes and edges back to whoever called 'trace'

def draw_dot(root):  # Define a function named 'draw_dot' to physically render the chart starting from 'root'
    dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # Create a blank canvas; format it as an SVG image, set direction Left-to-Right ('LR')
    
    nodes, edges = trace(root)  # Call our 'trace' function from above to get the lists of all nodes and edges for this 'root'
    for n in nodes:  # Loop through every single node variable 'n' inside our 'nodes' set
        uid = str(id(n))  # Get Python's unique memory ID for this object and convert it to a string to use as a unique identifier ('uid')
        # for any value in the graph, create a rectangular ('record') node for it
        dot.node(name = uid, label = "{ data %.4f }" % (n.data, ), shape='record')  # Draw a rectangular box for the variable, showing its data to 4 decimal places
        if n._op:  # Check if this variable was created by a math operation (like '+' or '*') or if it's just a raw input
            # if this value is a result of some operation, create an op node for it
            dot.node(name = uid + n._op, label = n._op)  # Draw a small mathematical operator node (like a circle showing '+' or '*') next to the variable
            # and connect this node to it
            dot.edge(uid + n._op, uid)  # Draw an arrow pointing from the operation node directly into its resulting data box
            
    for n1, n2 in edges:  # Loop through all the saved relationship pairs (n1 is the source, n2 is the destination) in our 'edges' set
        # connect n1 to the op node of n2
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)  # Draw an arrow from the source data box ('n1') into the operation node that helped create 'n2'
        
    return dot  # Return the finished, fully drawn graphical chart object