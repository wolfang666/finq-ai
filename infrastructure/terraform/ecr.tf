resource "aws_ecr_repository" "api" {
  name                 = "finq-api"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Name = "finq-api"
  }
}

resource "aws_ecr_repository" "frontend" {
  name                 = "finq-frontend"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Name = "finq-frontend"
  }
}
