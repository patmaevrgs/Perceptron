# CMSC 170 Exercise 06: PERCEPTRON
# Task: Create a program that will take compute for the weights need to classify using Perceptrons.
# Submitted by: Patricia Mae I. Vargas
# Section: X-3L

def getPerceptron(x, weights, bias, wb): #function that gets the value of a
    #formula in slides; iterates thru elements of x and weights, multiplies them, sums them up and adds to b*wb
    a = sum(float(x[i]) * float(weights[i]) for i in range(len(x))) + bias * wb 
    return a #returns value of a

def classification(a, threshold): #function that determines classification y
    if a > threshold: #if a>threshold, y=1
        return 1
    else: #else, y=0
        return 0

def adjustWeights(weights, bias, wb, learningr, recentx, z, y): #adjusts weights of x-values and bias to adapt to desired classification
    #formula in slides
    adjustedweights = [weights[i] + learningr * recentx[i] * (z - y) for i in range(len(weights))]
    adjustedwb= wb + (learningr * bias * (z - y)) #formula in slides
    return adjustedweights, adjustedwb #returns updated weights of x and bias weight

def writeOutput(outputfile, iteration, table): #function that writes the results to output.txt
    with open(outputfile, 'a') as f: #opens file in append mode so it would not clear the file's content
        f.write(f'Iteration {iteration}:\n')
        label = '\t'.join([f'{col:<8}' for col in table[0]])
        f.write(f'{label}\n')
        for row in table[1:]: #iterates through the table
            roundedrow = [f'{round(float(value), 2)}' for value in row] #rounds all values to 2 decimal places
            formattedrow = '\t'.join([f'{value:<8}' for value in roundedrow])
            f.write(f'{formattedrow}\n')
        f.write('\n')

#function that checks if weights have converged across all data poiints
def checkifAllconverged(data, weights, bias, wb, threshold):
    for x, z in data: #iterates thru all data points
        a = getPerceptron(x, weights, bias, wb) #calculates a
        y = classification(a, threshold) #calculates y
        if y != z: #if y!=z, then there's misclassification, and weights have not yet converged
            return False
    return True #weights have converged if no misclassification

def mainPerceptron(inputfile, outputfile): #main function that contains the process of classifying using perceptrons
    with open(inputfile, 'r') as f: #reads input.txt and gets the parameters and data points from input file
        learningr = float(f.readline()) #learningrate
        threshold = float(f.readline()) #threshold
        bias = float(f.readline()) #bias
        data = []

        for line in f: #reads data points and desired output(z) from input file
            val = list(map(float, line.split())) 
            x = val[:-1]
            z = val[-1]
            data.append((x, z)) #each data point is represented as a pair (x,z)

    #initialization
    colnum = len(data[0][0]) #num of columns is determined by num of features in each data point
    weights = [0.0] * colnum
    wb = 0.0
    max = 1000 #max num of iterations 

    with open(outputfile, 'w') as f: #opens output.txt file for writing
        iteration = 1
        recentweight = None

        #main loop for iterating thru the process
        while iteration <= max: #runs for a max of 1000 iterations or until table is converged
            #in each iteration, a table is constructed; initialized w/ column labels, and used to organize results for each data point
            table = [['x' + str(i) for i in range(colnum)] + ['b'] + ['w' + str(i) for i in range(colnum)] + ['wb', 'a', 'y', 'z']]

            #iterating thru data points
            for i in data: #for each data point
                x, z = i  #x and z are extracted from data point
                a = getPerceptron(x, weights, bias, wb) #calculates a for current data point
                y = classification(a, threshold) #resulting a is classified based on threshold
                weights, wb = adjustWeights(weights, bias, wb, learningr, x, z, y) #update weights and wb if there's misclassification

                #constructs a row for current iteration to update table
                row = [f'{xi}' for xi in x] + [f'{bias}'] + [f'{wi}' for wi in weights] + [f'{wb}', f'{a}', f'{y}', f'{z}']
                table.append(row) #row is added to the table


            writeOutput(outputfile, iteration, table) #write results of current iteration to output.txt

            if recentweight is not None and recentweight == weights: #if weights have converged/produces the same weights for each feature vector
                if checkifAllconverged(data, weights, bias, wb, threshold): #checks if there are misclassifications
                    break #if weights have converged, breaks out of loop
            
            recentweight = list(weights) #updates recent weights w/ current weights
            iteration += 1 #iteration count is incremented

mainPerceptron("input.txt", "output.txt")

