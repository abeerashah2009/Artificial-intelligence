import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = [
('I love this movie, it is wonderful',1),
('What a great and amazing film',1),
('The acting was excellent and I enjoyed it',1),
('A fantastic story with a happy ending',1),
('I really like this brilliant product',1),
('Great service and a very friendly team',1),
('This is the best meal I have ever had',1),
('Wonderful experience, I would love to come again',1),
('I hate this movie, it is terrible',0),
('What a bad and boring film',0),
('The acting was awful and I regretted watching it',0),
('A dreadful story with a sad ending',0),
('I really dislike this poor product',0),
('Terrible service and a very rude team',0),
('This is the worst meal I have ever had',0),
('Horrible experience, I would hate to come again',0)
]
texts = [t for t,y in data]
labels = [y for t,y in data]

X_train,X_test,y_train,y_test = train_test_split(
    texts,labels,test_size=0.25,random_state=42,stratify=labels)

print("Train size:",len(X_train),"Test size:",len(X_test))

for name, vectorizer in [("BOW",CountVectorizer()),("TF-IDF",TfidfVectorizer())]:
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    model = MultinomialNB().fit(Xtr,y_train)
    pred = model.predict(Xte)
    print(name,"shape:",Xtr.shape)
    if name == "TF-IDF":
        print("TF-IDF row norms:",np.round(np.linalg.norm(Xtr.toarray(),axis=1),3))
    print(name,"Naive Bayes Accuracy:",accuracy_score(y_test,pred))
