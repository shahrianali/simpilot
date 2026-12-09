from django.contrib.auth import get_user_model
from django.test import Client, TestCase
from django.urls import reverse

from .models import Workspace


class WorkspaceAccessTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.owner = get_user_model().objects.create_user("owner", password="test-only-password")
        cls.viewer = get_user_model().objects.create_user("viewer")
        cls.other = get_user_model().objects.create_user("other")

    def test_signed_in_directory_and_csrf(self):
        client = Client(enforce_csrf_checks=True)
        directory = reverse("workspaces")
        self.assertRedirects(client.get(directory), reverse("workspace_login") + "?next=" + directory)
        login = reverse("workspace_login")
        client.get(login)
        client.post(login, {"username": "owner", "password": "test-only-password",
                            "csrfmiddlewaretoken": client.cookies["csrftoken"].value})
        self.assertEqual(client.post(directory, {"name": "Private"}).status_code, 403)
        token = client.cookies["csrftoken"].value
        response = client.post(directory, {"name": "Private", "owner": self.other.pk,
                                           "csrfmiddlewaretoken": token})
        workspace = Workspace.objects.get()
        self.assertRedirects(response, reverse("workspace_detail", args=[workspace.pk]))
        self.assertEqual(workspace.owner_id, self.owner.pk)
        client.post(reverse("workspace_logout"), {"csrfmiddlewaretoken": token})
        self.assertEqual(client.get(directory).status_code, 302)

    def test_owner_controls_visibility_and_revocation(self):
        workspace = Workspace.objects.create(name="Private heat studies", owner=self.owner)
        Workspace.objects.create(name="Unrelated", owner=self.other)
        detail = reverse("workspace_detail", args=[workspace.pk])
        access = reverse("workspace_access", args=[workspace.pk])
        directory = reverse("workspaces")
        grant = {"action": "grant", "username": "viewer"}
        self.client.force_login(self.other)
        self.assertNotContains(self.client.get(directory), workspace.name)
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.assertEqual(self.client.post(access, grant).status_code, 404)
        self.client.force_login(self.owner)
        for _ in range(2):
            self.assertRedirects(self.client.post(access, grant), detail)
        self.assertEqual(workspace.viewers.count(), 1)
        self.client.force_login(self.viewer)
        self.assertContains(self.client.get(directory), workspace.name)
        self.assertNotContains(self.client.get(directory), "Unrelated")
        self.assertContains(self.client.get(detail), "You have view access")
        self.assertEqual(self.client.post(access, {"action": "grant", "username": "other"}).status_code, 404)
        self.client.force_login(self.owner)
        self.assertRedirects(self.client.post(access, {"action": "revoke", "username": "viewer"}), detail)
        self.client.force_login(self.viewer)
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.assertNotContains(self.client.get(directory), workspace.name)
