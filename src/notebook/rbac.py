import json

def can_access(user,doc):
    if doc['status']!='Approved':
        return False
    
    if user['user_id'] in doc["explicit_user_grants"]:
        return True
    
    if "All" in doc["allowed_departments"]:
        return True

    if user["department"] in doc["allowed_departments"]:
        return True

    return False

def get_allowed_docs(user):
    with open("RBAC/documents_metadata.json", "r", encoding="utf-8") as f:
        all_docs = json.load(f)

    allowed = []
    for doc in all_docs:
        if can_access(user, doc):
            allowed.append(doc["doc_id"])
    return allowed